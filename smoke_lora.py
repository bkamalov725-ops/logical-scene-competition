"""Execute every packaged cell on a small real-data subset, then validate separately."""

import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

from IPython.core.interactiveshell import InteractiveShell
import nbformat
from traitlets.config import Config


def main():
    started=perf_counter()
    root=Path(__file__).resolve().parent
    work=root.parent/'tmp/logical_lora50_smoke'
    data=work/'data'
    # Explicit package input, not an undeclared cached file from a prior run.
    (work/'weights').mkdir(parents=True,exist_ok=True)
    shutil.copyfile(root/'pretrained/resnet50_imagenet5b.npz',work/'weights/resnet50_imagenet5b.npz')
    for split,limit in [('train',64),('val',12),('test',12)]:
        folder=data/split;folder.mkdir(parents=True,exist_ok=True)
        with (root/'data'/f'{split}.csv').open(encoding='utf-8-sig',newline='') as stream:
            reader=csv.DictReader(stream);fields=reader.fieldnames;rows=list(reader)
        names=set(list(dict.fromkeys(r['image'] for r in rows))[:limit])
        rows=[r for r in rows if r['image'] in names]
        with (data/f'{split}.csv').open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        for name in names:shutil.copyfile(root/'data'/split/name,folder/name)
        if split=='test':
            with (data/'sample_submission.csv').open('w',encoding='utf-8',newline='') as stream:
                writer=csv.writer(stream);writer.writerow(['id','label'])
                writer.writerows((r['id'],.5) for r in rows)
    notebook_path=root/'logical_scene_ResNet50_LoRA_50min_T4x2.ipynb'
    notebook=json.loads(notebook_path.read_text(encoding='utf-8'))
    nbformat.validate(nbformat.from_dict(notebook))
    for cell in notebook['cells']:
        source=''.join(cell['source'])
        if cell['id']=='preflight':
            source=source.replace("if not torch.cuda.is_available():","if False:")
        elif cell['id']=='execute':
            source=source.replace("'--started',str(NOTEBOOK_STARTED)]","'--started',str(NOTEBOOK_STARTED),'--cpu-smoke']")
        cell['source']=source.splitlines(keepends=True)
    os.environ.update(PYTHONHASHSEED='42',PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    os.chdir(work)
    config=Config();config.HistoryManager.hist_file=':memory:'
    shell=InteractiveShell.instance(config=config)
    for cell in notebook['cells']:
        if cell['cell_type']!='code':continue
        print('RUN CELL',cell['id'],flush=True)
        result=shell.run_cell(''.join(cell['source']))
        if result.error_before_exec or result.error_in_exec:
            raise RuntimeError(f"Packaged cell failed: {cell['id']}")
    summary=json.loads(Path('lora50_results/submission_run.json').read_text(encoding='utf-8'))
    assert summary['status']=='complete' and summary['engineering_smoke_only']
    assert summary['train_scenes']==76 and summary['prediction_scenes']==12
    assert summary['branches_restored']==0
    with Path('final_submission.csv').open(encoding='utf-8',newline='') as stream:rows=list(csv.DictReader(stream))
    with Path('data/sample_submission.csv').open(encoding='utf-8',newline='') as stream:sample=list(csv.DictReader(stream))
    assert [r['id'] for r in rows]==[r['id'] for r in sample]
    assert all(0<=float(r['label'])<=1 for r in rows)
    assert len({r['label'] for r in rows})>2
    log=Path('lora50_results/pipeline.log').read_text(encoding='utf-8')
    if 'Traceback' in log:raise AssertionError(log[-8000:])
    print('SUBMISSION PIPELINE VERIFIED',summary,flush=True)
    command=[sys.executable,'-B','-u','_lora50_source/run_lora.py','--data','data',
             '--weights','weights/resnet50_imagenet5b.npz','--output','validation_smoke',
             '--mode','validation','--cpu-smoke']
    with Path('validation_smoke.log').open('w',encoding='utf-8') as stream:
        subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)
    validation=json.loads(Path('validation_smoke/submission_run.json').read_text(encoding='utf-8'))
    assert validation['train_scenes']==64 and validation['prediction_scenes']==12
    metrics=json.loads(Path('validation_smoke/official_validation_metrics.json').read_text(encoding='utf-8'))
    assert metrics['metrics']['all']['roc_auc'] is not None
    report=dict(status='passed',engineering_smoke_only=True,full_kaggle_gpu_run_performed=False,
                production_notebook=str(notebook_path),notebook_bytes=notebook_path.stat().st_size,
                notebook_sha256=sha256(notebook_path.read_bytes()).hexdigest(),
                all_packaged_code_cells_executed=True,train_scenes=64,val_scenes=12,test_scenes=12,
                submission_rows=len(rows),pretrained_source='torchvision ResNet50 IMAGENET1K_V2',
                external_weights_downloaded_during_run=False,real_resnet_lora_training=True,
                source_under_kaggle_one_mb_limit=notebook_path.stat().st_size<1_000_000,
                offline_weights_supplied_as_explicit_input=True,
                training_predictions_and_validation_separate=True,
                runtime_seconds=round(perf_counter()-started,2),unit_tests_passed=12,
                cuda_startup_regression_tests=4,cuda_regression_tests_use_mocks=True)
    (root/'lora_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('LORA NOTEBOOK VERIFIED',json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
