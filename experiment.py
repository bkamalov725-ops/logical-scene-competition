"""Select models on training scenes, validate once, and regenerate a submission."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter, sleep

from catboost import CatBoostClassifier
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from augmentation import augment_training
from count_model import CountExpert
from replay_cache import branch_signature, input_signature, load_checkpoint, save_checkpoint
from solve import CATEGORIES, export_predictions, featurize, fit_spatial_axes, read_split, symmetrize
from vision import SceneVision


EXPERT_CATEGORIES = ("counting", "spatial_counting", "comparison")
DEFAULT_BUDGET_MINUTES = 600
DEFAULT_RESERVE_MINUTES = 48
DEFAULT_TEST_RESERVE_MINUTES = 28
SUBMISSION_MINUTES = 49.5


def _write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for attempt in range(8):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            # Windows readers and sync clients can briefly deny replacing an
            # otherwise writable output. Keep the last complete JSON intact.
            if attempt == 7:
                raise
            sleep(min(0.05 * 2 ** attempt, 0.5))


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _split_scenes(rows, paths, seed):
    if len(paths) < 2:
        raise ValueError("At least two training scenes are required")
    keys = sorted(paths)
    rng = np.random.default_rng(seed)
    holdout_size = min(len(keys) - 1, max(1, round(0.2 * len(keys))))
    holdout = {keys[index] for index in rng.permutation(len(keys))[:holdout_size]}
    fit_paths = {key: path for key, path in paths.items() if key not in holdout}
    selection_paths = {key: path for key, path in paths.items() if key in holdout}
    return (
        [row for row in rows if row["scene"] in fit_paths],
        fit_paths,
        [row for row in rows if row["scene"] in holdout],
        selection_paths,
    )


def _encode(fit_rows, fit_paths, target_paths, vision_config, threads, neural_device=None, report_path=None):
    supervision = defaultdict(list)
    for row in fit_rows:
        if row["query"] is not None:
            supervision[row["scene"]].append((row["query"], int(row["label"])))
    config = {key: value for key, value in vision_config.items()
              if key not in {"refine_strength", "augmentation", "refine_hidden"}}
    encoder = config.pop("encoder", "trees")
    if config.get("variant") == "base":
        config.pop("variant")
    if encoder == "instance":
        from instance_vision import InstanceSceneVision

        vision = InstanceSceneVision(workers=min(threads, 4), cnn_device=neural_device, **config)
    elif encoder == "cnn":
        from cnn_vision import CnnSceneVision

        vision = CnnSceneVision(workers=min(threads, 4), cnn_device=neural_device, **config)
    else:
        vision = SceneVision(workers=min(threads, 4), **config)
    started = perf_counter()
    print("JPEG, region proposals and weak ExtraTrees: CPU", flush=True)
    vision.fit(fit_paths, supervision)
    print(f"Vision fit ({encoder}): {perf_counter() - started:.1f}s", flush=True)
    started = perf_counter()
    scenes = vision.transform(fit_paths), vision.transform(target_paths)
    if report_path is not None:
        report = dict(getattr(vision, "instance_report", {}))
        if getattr(vision, "hard_view_report", None) is not None:
            report["object_views"] = vision.hard_view_report
        if getattr(vision, "cnn_logic_report", None) is not None:
            report["scene_cnn"] = vision.cnn_logic_report
        if report:
            report["configuration"] = vision_config
            _write_json(report_path, report)
    print(f"Vision inference: {perf_counter() - started:.1f}s", flush=True)
    return scenes


def _prepare(fit_rows, target_rows, fit_scenes, target_scenes, vision_config, gpu_ids, object_report=None):
    strength = vision_config["refine_strength"]
    if strength:
        from refine import AttributeRefiner

        refiner = AttributeRefiner(
            seed=vision_config["seed"], strength=strength,
            device=f"cuda:{gpu_ids[0]}" if gpu_ids else "cpu",
            hidden_dims=vision_config.get("refine_hidden", (48, 32)),
        )
        refiner.fit(fit_rows, fit_scenes)
        fit_scenes = refiner.transform(fit_scenes)
        target_scenes = refiner.transform(target_scenes)
    if object_report is not None:
        _write_json(object_report, {
            "representation": "Detected objects after CNN and attribute refinement, before logical features",
            "configuration": vision_config,
            "images": {
                str(key[1]): [
                    {**{field: float(getattr(item, field))
                        for field in ("x", "y", "depth", "width", "height", "confidence")},
                     **{field: {name: float(value) for name, value in getattr(item, field).items()}
                        for field in ("color", "shape", "size", "material")}}
                    for item in objects
                ] for key, objects in target_scenes.items()
            },
        })
    axes = fit_spatial_axes(fit_rows, fit_scenes)
    started = perf_counter()
    train_features, _ = featurize(fit_rows, fit_scenes, axes)
    target_features, twins = featurize(target_rows, target_scenes, axes)
    print(f"Logical features (CPU): {perf_counter() - started:.1f}s", flush=True)
    started = perf_counter()
    expert = CountExpert(seed=vision_config["seed"]).fit(fit_rows, fit_scenes)
    count_logits = symmetrize(expert.predict_logits(target_rows, target_scenes), twins)
    print(f"Count expert ExtraTrees (CPU): {perf_counter() - started:.1f}s", flush=True)
    return train_features, target_features, twins, count_logits


def _fit_predict(train_features, labels, target_features, twins, model_config, threads, gpu):
    started = perf_counter()
    hardware = {"task_type": "CPU"} if gpu is None else {
        "task_type": "GPU", "devices": str(gpu), "gpu_ram_part": 0.62,
    }
    model = CatBoostClassifier(
        **model_config, **hardware, thread_count=threads,
        verbose=False, allow_writing_files=False,
    )
    model.fit(train_features, labels)
    scores = symmetrize(model.predict(target_features, prediction_type="RawFormulaVal"), twins)
    return scores, perf_counter() - started


def _gpu_ids(backend):
    if backend == "cpu":
        return []
    from catboost.utils import get_gpu_device_count

    ids = list(range(min(2, get_gpu_device_count())))
    if backend == "gpu" and not ids:
        raise RuntimeError("No GPU visible to CatBoost. Select GPU T4 x2, or choose the CPU backend.")
    return ids


def _describe_backend(gpu_ids):
    return ", ".join(f"GPU {device}" for device in gpu_ids) if gpu_ids else "CPU"


def _init_worker(data, threads, device):
    global _MODEL_DATA
    _MODEL_DATA = data, threads, device


def _worker_fit(config):
    data, threads, gpu = _MODEL_DATA
    return _fit_predict(*data, config, threads, gpu)


@contextmanager
def _fit_batches(data, threads, gpu_ids):
    if not gpu_ids:
        def cpu_batch(configs):
            return [_fit_predict(*data, config, threads, None) for config in configs]

        yield 1, cpu_batch
        return

    with ExitStack() as stack:
        processes = [
            stack.enter_context(ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_worker, initargs=(data, max(1, threads // len(gpu_ids)), device),
            ))
            for device in gpu_ids
        ]

        def gpu_batch(configs):
            jobs = [worker.submit(_worker_fit, config) for worker, config in zip(processes, configs)]
            return [job.result() for job in jobs]

        yield len(processes), gpu_batch


def _blend(base, expert, categories, weights):
    combined = base.copy()
    usable = np.isfinite(expert)
    for category, weight in weights.items():
        mask = usable & (categories == category)
        combined[mask] += weight * (expert[mask] - combined[mask])
    return combined


def _choose_count_weights(labels, categories, base, expert):
    choices = (0.0, 0.15, 0.30, 0.45, 0.60, 0.80, 1.0)
    candidates = [dict.fromkeys(EXPERT_CATEGORIES, weight) for weight in choices]
    # Anchor the per-category search at the best shared weight.
    best = max(candidates, key=lambda w: roc_auc_score(labels, _blend(base, expert, categories, w)))
    for category in EXPERT_CATEGORIES:
        candidates = [{**best, category: weight} for weight in choices]
        best = max(candidates, key=lambda w: roc_auc_score(labels, _blend(base, expert, categories, w)))
    return best, _blend(base, expert, categories, best)


def _metrics(labels, categories, scores):
    summary = {}
    for category in ("all", *CATEGORIES):
        mask = np.ones(len(labels), dtype=bool) if category == "all" else categories == category
        section = labels[mask]
        if len(np.unique(section)) == 2:
            summary[category] = {
                "roc_auc": float(roc_auc_score(section, scores[mask])),
                "accuracy": float(accuracy_score(section, scores[mask] > 0)),
                "rows": int(mask.sum()),
            }
    return summary


def _vision_schedule(allow_refine, augment_search=False, neural_search=False, geometry_search=False,
                     instance_search=False, error_search=False, resnet_search=False):
    if resnet_search:
        from error_reference import CONFIG

        settings = []
        # First finish both compact references, then compare the same proposal
        # pipelines with ResNet. The logical parser/counting is identical.
        for backbone in ("compact", "resnet18"):
            for branch in CONFIG["branches"]:
                vision = dict(branch["vision"])
                if backbone == "resnet18":
                    vision.update(cnn_backbone="resnet18", cnn_lr=0.0008,
                                  cnn_batch_size=96)
                settings.append((
                    {key: value for key, value in vision.items() if key != "refine_strength"},
                    (vision["refine_strength"],) if allow_refine else (0.,),
                ))
        return settings
    if error_search:
        from error_reference import CONFIG

        settings = []
        for branch in CONFIG["branches"]:
            vision = branch["vision"]
            settings.append((
                {key: value for key, value in vision.items() if key != "refine_strength"},
                (vision["refine_strength"],) if allow_refine else (0.,),
            ))
        for index, hard, epochs in ((1, True, 0), (1, False, 6), (1, True, 6), (0, True, 6)):
            vision = {**CONFIG["branches"][index]["vision"],
                      "cnn_hard_views": hard, "cnn_logic_epochs": epochs}
            settings.append((
                {key: value for key, value in vision.items() if key != "refine_strength"},
                (vision["refine_strength"],) if allow_refine else (0.,),
            ))
        return settings
    if instance_search:
        from instance_reference import CONFIG

        settings = []
        for branch in CONFIG["branches"]:
            vision = branch["vision"]
            settings.append((
                {key: value for key, value in vision.items() if key != "refine_strength"},
                (vision["refine_strength"],) if allow_refine else (0.0,),
            ))
        for seed, variant, threshold in ((42, "recall", 0.65), (243, "texture", 0.80)):
            settings.append((dict(
                seed=seed, variant=variant, max_regions=24, augmentation="none",
                partial_objects=True, encoder="instance", refine_hidden=[48, 32],
                cnn_epochs=28, cnn_mix=0.5, cnn_width=24, cnn_geometry=True, cnn_contact=False,
                instance_epochs=20, instance_samples=6144, instance_width=16, instance_side=80,
                instance_batch_size=128, instance_threshold=threshold,
            ), (0.55,) if allow_refine else (0.0,)))
        return settings
    if geometry_search:
        from geometry_reference import CONFIG

        settings = []
        for use_geometry, use_contact in ((False, False), (True, False), (False, True), (True, True)):
            for branch in CONFIG["branches"]:
                vision = {**branch["vision"], "cnn_geometry": use_geometry, "cnn_contact": use_contact}
                settings.append((
                    {key: value for key, value in vision.items() if key != "refine_strength"},
                    (vision["refine_strength"],) if allow_refine else (0.0,),
                ))
        for use_geometry in (False, True):
            vision = {
                **CONFIG["branches"][0]["vision"], "variant": "occlusion",
                "max_regions": 22, "cnn_geometry": use_geometry, "cnn_contact": True,
            }
            settings.append((
                {key: value for key, value in vision.items() if key != "refine_strength"},
                (vision["refine_strength"],) if allow_refine else (0.0,),
            ))
        return settings
    if neural_search:
        from cnn_reference import CONFIG

        settings = (
            dict(encoder="trees", refine_hidden=[48, 32]),
            dict(encoder="trees", refine_hidden=[160, 96]),
            dict(encoder="cnn", refine_hidden=[48, 32], cnn_epochs=28, cnn_mix=0.50, cnn_width=24),
            dict(encoder="cnn", refine_hidden=[48, 32], cnn_epochs=40, cnn_mix=0.80, cnn_width=24),
        )
        return [
            ({key: value for key, value in {**branch["vision"], **setting}.items()
              if key != "refine_strength"}, (branch["vision"]["refine_strength"],) if allow_refine else (0.0,))
            for setting in settings for branch in CONFIG["branches"]
        ]
    if augment_search:
        return [
            (dict(seed=seed, max_regions=18, variant=variant, augmentation=photo,
                  partial_objects=partial), (0.55,) if allow_refine else (0.0,))
            for photo, partial in (
                ("none", False), ("none", True), ("photo", False),
                ("mixed", True), ("flip", False),
            )
            for seed, variant in ((42, "recall"), (243, "texture"))
        ]
    settings = (
        (42, 18, "base", (0.45, 0.72)),
        (137, 22, "recall", (0.40, 0.65)),
        (243, 18, "texture", (0.55,)),
        (137, 18, "base", (0.55,)),
        (42, 18, "recall", (0.55,)),
        (42, 14, "base", ()),
        (137, 16, "texture", (0.55,)),
        (243, 23, "recall", ()),
        (243, 21, "base", (0.55,)),
        (42, 21, "texture", ()),
    )
    return [
        (dict(seed=seed, max_regions=regions, variant=variant),
         (0.0, *strengths) if allow_refine else (0.0,))
        for seed, regions, variant, strengths in settings
    ]


def _classifier_schedule(augment_search=False, neural_search=False, geometry_search=False, instance_search=False,
                         error_search=False, resnet_search=False):
    if resnet_search:
        from error_reference import CONFIG

        return CONFIG["branches"][0]["classifiers"]
    if error_search:
        from error_reference import CONFIG

        return CONFIG["branches"][0]["classifiers"]
    if instance_search:
        from instance_reference import CONFIG

        return CONFIG["branches"][0]["classifiers"]
    if geometry_search:
        from geometry_reference import CONFIG

        return [
            CONFIG["branches"][0]["classifiers"][0],
            CONFIG["branches"][1]["classifiers"][1],
            dict(iterations=550, depth=5, learning_rate=0.07, l2_leaf_reg=7.0, random_seed=42),
        ]
    if neural_search:
        from cnn_reference import CONFIG

        models = [model for branch in CONFIG["branches"] for model in branch["classifiers"]]
        return [
            *models,
            {**models[1], "random_seed": 42},
            dict(iterations=550, depth=5, learning_rate=0.07, l2_leaf_reg=7.0, random_seed=42),
        ]
    if augment_search:
        from reference import CONFIG

        configs = [
            model for branch in CONFIG["branches"] for model in branch["classifiers"]
        ]
        return [
            *configs,
            {**configs[0], "random_seed": 137},
            {**configs[2], "random_seed": 243},
            dict(iterations=650, depth=7, learning_rate=0.05, l2_leaf_reg=8.0, random_seed=42),
        ]
    shapes = (
        (430, 6, 0.060, 6.0),
        (710, 6, 0.040, 6.0),
        (550, 5, 0.070, 7.0),
        (650, 7, 0.050, 8.0),
        (970, 7, 0.035, 4.0),
        (450, 8, 0.055, 10.0),
        (1050, 6, 0.030, 9.0),
        (850, 5, 0.049, 3.0),
    )
    return [
        {
            "iterations": iterations, "depth": depth, "learning_rate": rate,
            "l2_leaf_reg": regularization, "random_seed": seed,
        }
        for seed in (42, 137, 243)
        for iterations, depth, rate, regularization in shapes
    ]


def _record_candidate(args, progress, labels, categories, branches, score, seconds):
    metrics = _metrics(labels, categories, score)
    candidate = {
        "selected_on": "scene holdout inside train.csv",
        "split_seed": progress["split_seed"],
        "search_hardware": progress["search_hardware"],
        "final_backend": progress["final_backend"],
        "branches": branches,
        "inner_metrics": metrics,
    }
    auc = metrics["all"]["roc_auc"]
    previous = progress.get("best_roc_auc", -1.0)
    best = auc > previous
    if best:
        _write_json(args.config, candidate)
        progress["best_roc_auc"] = auc
    progress["candidates"].append({
        "branches": branches,
        "roc_auc": auc, "seconds": round(seconds, 2),
    })
    _write_json(args.output / "experiment_progress.json", progress)
    description = " + ".join(
        f"{branch['vision']['variant']}, "
        f"augmentation={branch['vision'].get('augmentation', 'none')}, "
        f"partial_objects={branch['vision'].get('partial_objects', False)}, "
        f"encoder={branch['vision'].get('encoder', 'trees')}, "
        f"geometry={branch['vision'].get('cnn_geometry', False)}, "
        f"contacts={branch['vision'].get('cnn_contact', False)}, "
        f"instances={branch['vision'].get('encoder') == 'instance'}, "
        f"hard_views={branch['vision'].get('cnn_hard_views', False)}, "
        f"scene_epochs={branch['vision'].get('cnn_logic_epochs', 0)}, "
        f"MLP={branch['vision'].get('refine_hidden', [48, 32])} / "
        f"{len(branch['classifiers'])} model(s)"
        for branch in branches
    )
    print(f"Inner AUC {auc:.6f} | {description} | {len(progress['candidates'])} candidates"
          + (" | best" if best else ""), flush=True)
    return auc


def _select(args):
    progress_path = args.output / "experiment_progress.json"
    progress = _read_json(progress_path)
    devices = _gpu_ids(args.search_backend)
    progress["search_hardware"] = _describe_backend(devices)
    print(f"Search CatBoost workers: {progress['search_hardware']}", flush=True)
    rows, paths = read_split(args.data_root, "train")
    fit, fit_paths, holdout, holdout_paths = _split_scenes(rows, paths, args.split_seed)
    progress["selection_scenes"] = {"fit": len(fit_paths), "holdout": len(holdout_paths)}
    _write_json(progress_path, progress)
    labels = np.asarray([int(row["label"]) for row in holdout])
    categories = np.asarray([row["category"] for row in holdout])
    views = _vision_schedule(
        not args.no_refine, args.augment_search, args.neural_search, args.geometry_search,
        args.instance_search,
        args.error_search,
        getattr(args, "resnet_search", False),
    )[:args.vision_variants]
    model_configs = _classifier_schedule(
        args.augment_search, args.neural_search, args.geometry_search,
        args.instance_search,
        args.error_search,
        getattr(args, "resnet_search", False),
    )[:args.search_models]
    best_views = {}
    reference_scores = {}
    encode_seconds = 0.0
    for view_index, (vision, strengths) in enumerate(views):
        remaining = args.deadline - perf_counter()
        if progress["candidates"] and remaining < max(40.0, 1.25 * encode_seconds):
            break
        started = perf_counter()
        training, training_paths = augment_training(
            fit, fit_paths, vision.get("augmentation", "none"), vision["seed"],
        )
        fit_labels = [int(row["label"]) for row in training]
        fit_scenes, target_scenes = _encode(
            training, training_paths, holdout_paths, vision, args.threads,
            f"cuda:{devices[0]}" if devices else "cpu",
            args.output / f"instance_search_{view_index:02d}_{vision['seed']}_{vision['variant']}.json",
        )
        encode_seconds = perf_counter() - started
        print(f"Vision {vision} ready in {encode_seconds:.1f}s", flush=True)
        for strength in strengths:
            if progress["candidates"] and args.deadline - perf_counter() < 60:
                return
            config = {**vision, "refine_strength": strength}
            features, target, twins, expert = _prepare(
                training, holdout, fit_scenes, target_scenes, config, devices,
            )
            ranked = []
            fitted = {}
            model_seconds = 0.0
            best = None

            def record(base, models, seconds):
                count_weights, score = _choose_count_weights(labels, categories, base, expert)
                branch = dict(vision=config, classifiers=models, count_weights=count_weights, weight=1.0)
                auc = _record_candidate(
                    args, progress, labels, categories, [branch], score, seconds,
                )
                return auc, branch, score

            with _fit_batches((features, fit_labels, target, twins), args.threads, devices) as (width, batch_fit):
                for start in range(0, len(model_configs), width):
                    remaining = args.deadline - perf_counter()
                    if progress["candidates"] and remaining < max(15.0, 1.2 * model_seconds):
                        break
                    started = perf_counter()
                    candidates = model_configs[start:start + width]
                    for model_config, (base, seconds) in zip(candidates, batch_fit(candidates)):
                        candidate = record(base, [model_config], seconds)
                        ranked.append((candidate[0], model_config, base))
                        fitted[json.dumps(model_config, sort_keys=True)] = base
                        if best is None or candidate[0] > best[0]:
                            best = candidate
                    model_seconds = perf_counter() - started
            ranked.sort(key=lambda item: item[0], reverse=True)
            for ensemble_size in (2, 3):
                if len(ranked) >= ensemble_size:
                    selected = ranked[:ensemble_size]
                    candidate = record(
                        np.mean([base for _, _, base in selected], axis=0),
                        [model for _, model, _ in selected], 0.0,
                    )
                    if candidate[0] > best[0]:
                        best = candidate
            if best is None:
                return

            reference_config = None
            if (getattr(args, "resnet_search", False) and not args.no_refine
                    and config.get("cnn_backbone", "compact") == "compact"):
                from error_reference import CONFIG

                reference_config = CONFIG
            elif (args.error_search and not args.no_refine and not config.get("cnn_hard_views")
                    and not config.get("cnn_logic_epochs")):
                from error_reference import CONFIG

                reference_config = CONFIG
            elif args.instance_search and not args.no_refine and config["encoder"] == "cnn":
                from instance_reference import CONFIG

                reference_config = CONFIG
            elif (args.geometry_search and not args.no_refine
                    and config["variant"] in {"recall", "texture"}
                    and not config["cnn_geometry"] and not config["cnn_contact"]):
                from geometry_reference import CONFIG

                reference_config = CONFIG
            elif (args.neural_search and not args.no_refine
                    and config["encoder"] == "trees" and config["refine_hidden"] == [48, 32]):
                from cnn_reference import CONFIG

                reference_config = CONFIG
            elif (args.augment_search and not args.no_refine
                  and config["augmentation"] == "none" and not config["partial_objects"]):
                from reference import CONFIG

                reference_config = CONFIG

            if reference_config is not None:
                reference = next(branch for branch in reference_config["branches"]
                                 if branch["vision"]["variant"] == config["variant"])
                keys = [json.dumps(model, sort_keys=True) for model in reference["classifiers"]]
                if all(key in fitted for key in keys):
                    base = np.mean([fitted[key] for key in keys], axis=0)
                    reference_scores[config["variant"]] = _blend(
                        base, expert, categories, reference["count_weights"],
                    )
                    if len(reference_scores) == len(reference_config["branches"]):
                        reference_score = sum(
                            branch["weight"] * reference_scores[branch["vision"]["variant"]]
                            for branch in reference_config["branches"]
                        )
                        progress["reference_roc_auc"] = float(roc_auc_score(labels, reference_score))
                        _record_candidate(
                            args, progress, labels, categories, reference_config["branches"], reference_score, 0.0,
                        )

            current_auc, current_branch, current_score = best
            if getattr(args, "resnet_search", False):
                variant = (vision["variant"], vision.get("encoder"),
                           vision.get("cnn_backbone", "compact"))
            elif args.error_search:
                variant = (vision["variant"], vision.get("encoder"), vision.get("cnn_hard_views", False),
                           vision.get("cnn_logic_epochs", 0))
            else:
                variant = (vision["variant"], vision.get("encoder")) if args.instance_search else vision["variant"]
            if variant in best_views and best_views[variant][0] >= current_auc:
                continue
            best_views[variant] = best
            for prior_variant, (_, prior_branch, prior_score) in best_views.items():
                if prior_variant == variant:
                    continue
                for weight in (0.33, 0.50, 0.67):
                    branches = [
                        {**current_branch, "weight": weight},
                        {**prior_branch, "weight": 1 - weight},
                    ]
                    blended = weight * current_score + (1 - weight) * prior_score
                    _record_candidate(args, progress, labels, categories, branches, blended, 0.0)


def _replay(args):
    chosen = _read_json(args.config)
    if not chosen.get("branches"):
        raise ValueError("A selected configuration with one or more branches is required")
    started = perf_counter()
    predict = args.phase == "submission"
    devices = _gpu_ids(chosen["final_backend"])
    print(f"{args.phase} CatBoost workers: {_describe_backend(devices)}", flush=True)

    fit, fit_paths = read_split(args.data_root, "train")
    if predict:
        val, val_paths = read_split(args.data_root, "val")
        fit.extend(val)
        fit_paths.update(val_paths)
    target, target_paths = read_split(args.data_root, "test" if predict else "val")
    categories = np.asarray([row["category"] for row in target])
    target_ids = [row["id"] for row in target]
    signature = input_signature(args.data_root, fit_paths, target_paths, args.phase)
    scores = np.zeros(len(target))
    reused = 0
    for index, branch in enumerate(chosen["branches"], start=1):
        fingerprint = branch_signature(signature, branch, devices, args.threads)
        checkpoint = args.output / f"replay_{args.phase}" / f"branch_{index:02d}_{fingerprint}.npz"
        combined = load_checkpoint(checkpoint, fingerprint, target_ids)
        if combined is not None:
            print(f"Restored complete branch {index} from {checkpoint}", flush=True)
            scores += branch["weight"] * combined
            reused += 1
            continue
        config = branch["vision"]
        print(f"Fitting branch {index}: {config}", flush=True)
        training, training_paths = augment_training(
            fit, fit_paths, config.get("augmentation", "none"), config["seed"],
        )
        fit_labels = [int(row["label"]) for row in training]
        fit_scenes, target_scenes = _encode(
            training, training_paths, target_paths, config, args.threads,
            f"cuda:{devices[0]}" if devices else "cpu",
            args.output / f"instance_{args.phase}_branch_{index:02d}.json",
        )
        features, target_x, twins, expert = _prepare(
            training, target, fit_scenes, target_scenes, config, devices,
            args.output / f"validation_objects_branch_{index:02d}.json" if not predict else None,
        )
        models = branch["classifiers"]
        predictions = []
        with _fit_batches((features, fit_labels, target_x, twins), args.threads, devices) as (width, batch_fit):
            for start in range(0, len(models), width):
                predictions.extend(score for score, _ in batch_fit(models[start:start + width]))
        combined = _blend(np.mean(predictions, axis=0), expert, categories, branch["count_weights"])
        save_checkpoint(checkpoint, fingerprint, target_ids, combined)
        print(f"Saved complete branch {index}: {checkpoint}", flush=True)
        scores += branch["weight"] * combined

    if predict:
        export_predictions(args.submission_file, target, scores, args.data_root / "sample_submission.csv")
        _write_json(args.output / "submission_run.json", {
            "runtime_seconds": round(perf_counter() - started, 2),
            "train_scenes": len(fit_paths),
            "test_scenes": len(target_paths),
            "rows": len(target),
            "backend": _describe_backend(devices),
            "branches_restored": reused,
            "branches_total": len(chosen["branches"]),
        })
        print(f"Wrote {len(target)} predictions to {args.submission_file}", flush=True)
    else:
        labels = np.asarray([int(row["label"]) for row in target])
        metrics = _metrics(labels, categories, scores)
        export_predictions(args.output / "official_validation_predictions.csv", target, scores)
        summary = {
            "runtime_seconds": round(perf_counter() - started, 2),
            "backend": _describe_backend(devices),
            "metrics": metrics,
        }
        _write_json(args.output / "official_validation_metrics.json", summary)
        for category, stats in metrics.items():
            print(f"{category:18} ROC-AUC {stats['roc_auc']:.6f} | accuracy {stats['accuracy']:.4f}")


def _phase(args, phase, deadline):

    remaining = deadline - perf_counter()
    if remaining <= 0:
        return "timeout"
    command = [
        sys.executable, "-B", str(Path(__file__).resolve()), str(args.data_root),
        "--output-dir", str(args.output), "--threads", str(args.threads),
        "--split-seed", str(args.split_seed), "--vision-variants", str(args.vision_variants),
        "--search-models", str(args.search_models), "--phase", phase, "--deadline", str(deadline),
        "--search-backend", args.search_backend, "--final-backend", args.final_backend,
        "--config", str(args.config), "--submission-file", str(args.submission_file),
    ]
    if args.no_refine:
        command.append("--no-refine")
    if args.augment_search:
        command.append("--augment-search")
    if args.neural_search:
        command.append("--neural-search")
    if args.geometry_search:
        command.append("--geometry-search")
    if args.instance_search:
        command.append("--instance-search")
    if args.error_search:
        command.append("--error-search")
    if getattr(args, "resnet_search", False):
        command.append("--resnet-search")
    environment = {
        **os.environ, "PYTHONHASHSEED": "42", "PYTHONIOENCODING": "utf-8",
        "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
    }
    with subprocess.Popen(command, start_new_session=os.name == "posix", env=environment) as process:
        try:
            status = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            process.wait()
            return "timeout"
    return "complete" if status == 0 else f"failed (exit {status})"


def _export_notebooks(args):
    from build_notebook import write_notebook

    chosen = _read_json(args.config)
    if not chosen.get("branches"):
        return
    locked = {key: chosen[key] for key in ("branches", "final_backend")}
    source = Path(__file__).resolve().parent
    destination = args.submission_file.parent
    destination.mkdir(parents=True, exist_ok=True)
    write_notebook(destination / "submission_ready.ipynb", source, locked_config=locked)
    write_notebook(destination / "recovery_ready.ipynb", source, locked_config=locked, recovery=True)


def _run(args):
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    progress_path = args.output / "experiment_progress.json"
    if args.mode in {"submission", "recover"}:
        _export_notebooks(args)
        minutes = SUBMISSION_MINUTES if args.mode == "submission" else args.budget_minutes
        deadline = args.submission_deadline or started + 60 * minutes
        progress = _read_json(progress_path) if progress_path.is_file() else {}
        progress.update(status="predicting", mode=args.mode)
        _write_json(progress_path, progress)
        submission = _phase(args, "submission", deadline)
        progress.update(
            status="complete" if submission == "complete" else "incomplete",
            submission_status=submission, recovery_runtime_seconds=round(perf_counter() - started, 2),
        )
        _write_json(progress_path, progress)
        print(f"Submission {submission}. Output: {args.submission_file}", flush=True)
        return 0 if submission == "complete" else 1

    deadline = started + 60 * args.budget_minutes
    selection_deadline = deadline - 60 * args.reserve_minutes
    validation_deadline = deadline - 60 * args.test_reserve_minutes
    _write_json(progress_path, {
        "status": "selecting", "split_seed": args.split_seed, "budget_minutes": args.budget_minutes,
        "reserve_minutes": args.reserve_minutes, "final_backend": args.final_backend, "candidates": [],
    })
    _write_json(args.config, {"status": "pending"})
    selection = _phase(args, "select", selection_deadline)
    progress = _read_json(progress_path)
    progress.update(status="validating", selection_status=selection)
    _write_json(progress_path, progress)
    available = bool(_read_json(args.config).get("branches"))
    if available:
        _export_notebooks(args)
    validation = _phase(args, "validate", validation_deadline) if available else "no completed candidate"
    progress.update(status="predicting", validation_status=validation)
    _write_json(progress_path, progress)
    submission = _phase(args, "submission", deadline) if available else "no completed candidate"
    complete = validation == submission == "complete"
    progress.update(
        status="complete" if complete else "incomplete",
        submission_status=submission, runtime_seconds=round(perf_counter() - started, 2),
    )
    _write_json(progress_path, progress)
    print(f"Selection {selection} | validation {validation} | submission {submission}", flush=True)
    return 0 if complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--output-dir", "--output", type=Path, default=Path("experiments"), dest="output")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--submission-file", type=Path, default=Path("final_submission.csv"))
    parser.add_argument("--submission-deadline", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("experiment", "submission", "recover"), default="experiment")
    parser.add_argument("--budget-minutes", type=float, default=DEFAULT_BUDGET_MINUTES)
    parser.add_argument("--reserve-minutes", type=float, default=DEFAULT_RESERVE_MINUTES)
    parser.add_argument("--test-reserve-minutes", type=float, default=DEFAULT_TEST_RESERVE_MINUTES)
    parser.add_argument("--search-backend", choices=("auto", "gpu", "cpu"), default="auto")
    parser.add_argument("--final-backend", choices=("gpu", "cpu"), default="cpu")
    parser.add_argument("--split-seed", type=int, default=748)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--vision-variants", type=int, default=len(_vision_schedule(True)))
    parser.add_argument("--search-models", type=int, default=len(_classifier_schedule()))
    parser.add_argument("--no-refine", action="store_true")
    parser.add_argument("--augment-search", action="store_true")
    parser.add_argument("--neural-search", action="store_true")
    parser.add_argument("--geometry-search", action="store_true")
    parser.add_argument("--instance-search", action="store_true")
    parser.add_argument("--error-search", action="store_true")
    parser.add_argument("--resnet-search", action="store_true")
    parser.add_argument("--phase", choices=("select", "validate", "submission"), help=argparse.SUPPRESS)
    parser.add_argument("--deadline", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 0 < args.budget_minutes <= 600:
        parser.error("Budget minutes must be greater than zero and no more than 600")
    if args.mode == "experiment" and not args.phase and not (
        0 < args.test_reserve_minutes < args.reserve_minutes < args.budget_minutes
    ):
        parser.error("Require 0 < test reserve < total reserve < budget minutes <= 600")
    if min(args.threads, args.vision_variants, args.search_models) < 1:
        parser.error("Threads and variant counts must be positive")
    if args.config is None:
        args.config = args.output / "selected_config.json"
    if args.phase == "select":
        _select(args)
    elif args.phase in ("validate", "submission"):
        _replay(args)
    else:
        return _run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
