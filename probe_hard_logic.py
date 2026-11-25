"""Compare targeted repairs using a scene holdout drawn only from train.csv."""

from collections import defaultdict
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import torch

from augmentation import augment_training
from cnn_vision import CnnSceneVision, _pixels
from experiment import _fit_predict, _metrics, _prepare, _split_scenes
from hard_views import degrade_resolution, isolate_objects, occlude_objects
from scene_cnn import refine_scene_cnn
from solve import read_split


def preview(vision, output):
    examples = {}
    for items in vision.training_proposals.values():
        for item in items:
            entry = vision._labels.get(id(item), {}).get("shape")
            if entry and entry[1] >= 0.99 and entry[0] not in examples and item.patch is not None:
                if item.detection.confidence > 0.8 and (item.patch[3] > 127).sum() > 150:
                    examples[entry[0]] = item
    if len(examples) < 3:
        return
    names = ["cube", "sphere", "cylinder"]
    originals = _pixels(torch.from_numpy(np.stack([examples[name].patch for name in names])), torch.device("cpu"))
    isolated, _ = isolate_objects(originals, torch.Generator().manual_seed(42), 1.)
    donors = originals[[1, 2, 0]]
    occluded, _, used = occlude_objects(originals, donors, torch.Generator().manual_seed(748), 1.)
    for seed in range(749, 769):
        if used.all():
            break
        extra, _, chosen = occlude_objects(originals, donors, torch.Generator().manual_seed(seed), 1., ~used)
        occluded = torch.where(chosen[:, None, None, None], extra, occluded)
        used |= chosen
    small, _ = degrade_resolution(originals, torch.Generator().manual_seed(42), 1.)
    canvas = Image.new("RGB", (4 * 150 + 80, 3 * 160 + 42), "white")
    draw = ImageDraw.Draw(canvas)
    for index, title in enumerate(("Original crop", "Only target", "Real occluder", "Low resolution")):
        draw.text((80 + index * 150 + 8, 12), title, fill="black")
    for row, name in enumerate(names):
        draw.text((6, 45 + row * 160 + 60), name, fill="black")
        for column, views in enumerate((originals, isolated, occluded, small)):
            rgb = np.clip((views[row, :3].numpy().transpose(1, 2, 0) + 1) * 127.5, 0, 255).astype(np.uint8)
            image = Image.fromarray(rgb).resize((140, 140), Image.Resampling.NEAREST)
            canvas.paste(image, (80 + column * 150, 42 + row * 160))
    canvas.save(output)


def main():
    root = Path(__file__).resolve().parent
    output = root / "results_best_0_99773/repair_probe"
    output.mkdir(parents=True, exist_ok=True)
    rows, paths = read_split(root / "data", "train")
    rng = np.random.default_rng(748)
    all_keys = sorted(paths)
    selected = {all_keys[index] for index in rng.permutation(len(all_keys))[:1000]}
    rows = [row for row in rows if row["scene"] in selected]
    paths = {key: path for key, path in paths.items() if key in selected}
    fit, fit_paths, holdout, holdout_paths = _split_scenes(rows, paths, 748)
    training, training_paths = augment_training(fit, fit_paths, "mixed", 42)
    supervision = defaultdict(list)
    for row in training:
        supervision[row["scene"]].append((row["query"], int(row["label"])))
    started = perf_counter()
    base = CnnSceneVision(
        seed=42, workers=4, max_regions=22, variant="occlusion", partial_objects=True,
        cnn_epochs=28, cnn_width=24, cnn_mix=0.5, cnn_geometry=False, cnn_contact=True,
        cnn_device="cpu",
    )
    base.fit(training_paths, supervision)
    preview(base, output / "augmentation_examples.png")
    labels = np.array([int(row["label"]) for row in holdout])
    categories = np.array([row["category"] for row in holdout])
    report = dict(source="1000 scenes from train.csv only", seed=748,
                  fitting_scenes=len(fit_paths), holdout_scenes=len(holdout_paths), cases={})
    all_scores = {}
    for name, hard, logic in (("baseline", False, 0), ("isolated_occluded_tiny", True, 0),
                               ("scene_logic", False, 6), ("both", True, 6)):
        case_started = perf_counter()
        vision = base if name == "baseline" else copy.copy(base)
        vision.cnn_fields = set(base.cnn_fields)
        vision.cnn_hard_views, vision.cnn_logic_epochs = hard, logic
        vision.hard_view_report, vision.cnn_logic_report = None, None
        if hard:
            vision._train_cnn()
        elif logic:
            vision.cnn = copy.deepcopy(base.cnn)
        if logic:
            refine_scene_cnn(vision, supervision, logic)
        fit_scenes, held_scenes = vision.transform(training_paths), vision.transform(holdout_paths)
        config = dict(seed=42, refine_strength=0.55, refine_hidden=[48, 32])
        x, target, twins, expert = _prepare(training, holdout, fit_scenes, held_scenes, config, [])
        model = dict(iterations=430, depth=6, learning_rate=0.06, l2_leaf_reg=6., random_seed=42)
        score, _ = _fit_predict(x, [int(row["label"]) for row in training], target, twins, model, 4, None)
        all_scores[name] = score
        report["cases"][name] = dict(
            metrics=_metrics(labels, categories, score), seconds=round(perf_counter()-case_started, 2),
            hard_views=vision.hard_view_report, logic=vision.cnn_logic_report,
        )
        report["runtime_seconds"] = round(perf_counter()-started, 2)
        (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        np.savez_compressed(output / "holdout_scores.npz", ids=np.array([row["id"] for row in holdout]),
                            labels=labels, categories=categories, **all_scores)
        print(f"PROBE {name}: AUC {roc_auc_score(labels,score):.7f}, "
              f"accuracy {np.mean((score>0)==labels):.5f}, elapsed={perf_counter()-started:.1f}s", flush=True)
    print("TRAIN HOLDOUT REPAIR COMPARISON COMPLETE", flush=True)


if __name__ == "__main__":
    main()
