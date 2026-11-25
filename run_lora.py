"""One fixed, fresh-training competition pipeline; no search or prediction caches."""

import argparse
from collections import defaultdict
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
from time import perf_counter

from catboost import CatBoostClassifier
import numpy as np
from scipy.special import expit
from sklearn.metrics import accuracy_score, roc_auc_score
import torch

from count_model import CountExpert
from lora_vision import LoraSceneVision
from refine import AttributeRefiner
from solve import export_predictions, featurize, fit_spatial_axes, read_split, symmetrize


DEFAULT_CONFIG = dict(
    seed=42, variant="recall", max_regions=24, bootstrap_scenes=1000,
    instance_epochs=20, instance_samples=6144, instance_width=16,
    instance_side=80, instance_batch_size=256, instance_threshold=.65,
    lora_epochs=18, lora_rank=8, lora_alpha=16, lora_lr=.001, lora_side=64,
)
CLASSIFIERS = [
    dict(iterations=710,depth=6,learning_rate=.04,l2_leaf_reg=6.,random_seed=137),
    dict(iterations=450,depth=8,learning_rate=.055,l2_leaf_reg=10.,random_seed=243),
]


def write_json(path,content):
    path.write_text(json.dumps(content,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def initialize_accelerator(cpu_smoke=False,seed=42):
    if cpu_smoke:
        return [],"cpu"
    if not torch.cuda.is_available():
        raise RuntimeError("Select GPU T4 x2. This notebook is not configured for a CPU competition run.")
    # This is a fresh subprocess. is_available()/manual_seed_all() need not
    # initialize CUDA's allocator; reset_peak_memory_stats() can fail here.
    # Initialize and probe each visible device, keeping the allocator's natural
    # process-lifetime peak counters instead of resetting them before first use.
    torch.cuda.init()
    torch.cuda.set_device(0)
    hardware=[]
    for i in range(torch.cuda.device_count()):
        probe=torch.empty(1,device=f"cuda:{i}")
        hardware.append(torch.cuda.get_device_name(i))
        del probe
    if not hardware:
        raise RuntimeError("CUDA initialized but no GPU is visible")
    torch.cuda.manual_seed_all(seed)
    return hardware,"cuda:0"


def memory_peaks(device_count):
    peaks,warnings=[],[]
    for i in range(device_count):
        try:
            peaks.append(round(torch.cuda.max_memory_allocated(i)/1024**2,1))
        except RuntimeError as error:
            # Optional diagnostics must not discard completed predictions.
            peaks.append(None)
            warnings.append(f"GPU {i} peak memory unavailable: {error}")
    return peaks,warnings


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--mode",choices=("submission","validation"),default="submission")
    parser.add_argument("--started",type=float)
    parser.add_argument("--cpu-smoke",action="store_true")
    args=parser.parse_args()
    started=args.started if args.started is not None else perf_counter()
    args.output.mkdir(parents=True,exist_ok=True)
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    torch.set_num_threads(min(4,os.cpu_count() or 2))
    hardware,device=initialize_accelerator(args.cpu_smoke)
    config=dict(DEFAULT_CONFIG)
    classifiers=[dict(c) for c in CLASSIFIERS]
    if args.cpu_smoke:
        config.update(bootstrap_scenes=64,instance_epochs=1,instance_samples=64,instance_width=8,
                      instance_side=48,instance_batch_size=32,lora_epochs=1,lora_side=48)
        classifiers=[dict(iterations=12,depth=3,learning_rate=.1,random_seed=137)]
    workers=min(4,os.cpu_count() or 2)
    write_json(args.output/"selected_config.json",dict(vision=config,classifiers=classifiers,
               count_weight=.15,mode=args.mode,offline_weights="torchvision ResNet50 IMAGENET1K_V2, 5-bit storage"))
    versions={k:version(k) for k in ("numpy","scipy","scikit-learn","catboost","Pillow","torch","torchvision")}
    write_json(args.output/"environment.json",dict(python=platform.python_version(),libraries=versions,gpus=hardware))
    timings={}

    def stage(name,function):
        now=perf_counter();print(f"START {name}, notebook elapsed={now-started:.1f}s",flush=True)
        result=function()
        timings[name]=round(perf_counter()-now,2)
        write_json(args.output/"stage_timing.json",timings)
        print(f"DONE {name}: {timings[name]}s",flush=True)
        return result

    fit,fit_paths=read_split(args.data,"train")
    if args.mode=="submission":
        val,val_paths=read_split(args.data,"val")
        fit.extend(val);fit_paths.update(val_paths)
    target,target_paths=read_split(args.data,"test" if args.mode=="submission" else "val")
    supervision=defaultdict(list)
    for row in fit:
        if row['query'] is not None:supervision[row['scene']].append((row['query'],int(row['label'])))
    vision=LoraSceneVision(pretrained_path=args.weights,workers=workers,
                           process_workers=1 if args.cpu_smoke else workers,cnn_device=device,**config)
    stage("fit_shared_objects_and_lora",lambda:vision.fit(fit_paths,supervision))
    fit_scenes=stage("training_objects",lambda:vision.transform(fit_paths))
    target_scenes=stage("prediction_objects",lambda:vision.transform(target_paths))
    write_json(args.output/"instance_report.json",vision.instance_report)
    write_json(args.output/"lora_report.json",vision.lora_report)
    # Release the visual networks before CatBoost/scene models need GPU memory.
    vision.cnn=None;vision.splitter=None;vision.training_proposals.clear()
    if device.startswith("cuda"):torch.cuda.empty_cache()
    refiner=AttributeRefiner(seed=42,strength=.55,hidden_dims=(48,32),device=device)
    stage("attribute_refiner",lambda:refiner.fit(fit,fit_scenes))
    fit_scenes=refiner.transform(fit_scenes);target_scenes=refiner.transform(target_scenes)
    axes=fit_spatial_axes(fit,fit_scenes)
    train_x,_=stage("training_logical_features",lambda:featurize(fit,fit_scenes,axes))
    target_x,twins=stage("prediction_logical_features",lambda:featurize(target,target_scenes,axes))
    labels=np.asarray([int(row['label']) for row in fit])
    def classifiers_predict():
        scores=[]
        for config in classifiers:
            backend=dict(task_type="GPU",devices="0",gpu_ram_part=.6) if device.startswith("cuda") else dict(task_type="CPU")
            model=CatBoostClassifier(**config,**backend,thread_count=workers,loss_function="Logloss",
                                     verbose=False,allow_writing_files=False)
            model.fit(train_x,labels)
            scores.append(symmetrize(model.predict(target_x,prediction_type="RawFormulaVal"),twins))
        return np.mean(scores,axis=0)
    scores=stage("caption_classifiers",classifiers_predict)
    expert=stage("count_expert",lambda:CountExpert(seed=42).fit(fit,fit_scenes))
    count=symmetrize(expert.predict_logits(target,target_scenes),twins)
    categories=np.asarray([row['category'] for row in target])
    for category in ("counting","spatial_counting","comparison"):
        selected=categories==category
        scores[selected]=.85*scores[selected]+.15*count[selected]
    csv_path=args.output/("final_submission.csv" if args.mode=="submission" else "official_validation_predictions.csv")
    export_predictions(csv_path,target,scores,args.data/"sample_submission.csv" if args.mode=="submission" else None)
    elapsed=perf_counter()-started
    peaks,memory_warnings=memory_peaks(len(hardware))
    summary=dict(status="complete",mode=args.mode,runtime_seconds=round(elapsed,2),
                 engineering_smoke_only=args.cpu_smoke,
                 within_50_minutes=elapsed<=3000,train_scenes=len(fit_paths),prediction_scenes=len(target_paths),
                 rows=len(target),backend=hardware or ["CPU smoke"],branches_restored=0,branches_total=1,
                 seed=42,architecture="ResNet50 ImageNet + layer4 LoRA + contour CNN + instance splitter + logic + CatBoost",
                 peak_vram_mb=peaks,memory_stats_warnings=memory_warnings)
    write_json(args.output/"submission_run.json",summary)
    if args.mode=="validation":
        truth=np.asarray([int(row['label']) for row in target]);metrics={}
        for category in ("all",*sorted(set(categories))):
            select=np.ones(len(target),dtype=bool) if category=="all" else categories==category
            y=truth[select];p=scores[select]
            metrics[category]=dict(roc_auc=roc_auc_score(y,p) if len(set(y))>1 else None,
                                   accuracy=accuracy_score(y,p>0),rows=int(select.sum()))
        write_json(args.output/"official_validation_metrics.json",dict(metrics=metrics,runtime_seconds=round(elapsed,2)))
        print(json.dumps(metrics,indent=2),flush=True)
    print(json.dumps(summary,indent=2),flush=True)
    if elapsed>3000 and not args.cpu_smoke:
        raise RuntimeError("Output was generated but the competition 50-minute rule was not met")
    print(f"COMPLETE: {csv_path}",flush=True)


if __name__=="__main__":main()
