"""Compare proposal confidence on a scene holdout inside the training set."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from experiment import _split_scenes
from solve import count_distribution, read_split
from vision import SceneVision


def check(root, output):
    rows, paths = read_split(root, "train")
    fit, fit_paths, holdout, holdout_paths = _split_scenes(rows, paths, 748)
    supervision = defaultdict(list)
    for row in fit:
        supervision[row["scene"]].append((row["query"], int(row["label"])))
    queries = [
        row for row in holdout if row["category"] == "counting"
        and not (row["query"].subject.shape or row["query"].subject.size or row["query"].subject.material)
    ]
    targets = {row["scene"]: holdout_paths[row["scene"]] for row in queries}
    results = {}
    for variant, maximum in (("recall", 18), ("occlusion", 22)):
        started = perf_counter()
        detector = SceneVision(seed=42, variant=variant, max_regions=maximum, workers=3)
        detector.fit(fit_paths)
        detector.training_proposals = detector._extract_all(fit_paths)
        detector._fit_existence(supervision)
        proposed = detector._extract_all(targets)
        records = []
        for row in queries:
            query = row["query"]
            regions = proposed[row["scene"]]
            confidence = detector._confidence(regions)
            if query.subject.color:
                confidence *= [item.detection.color[query.subject.color] for item in regions]
            distribution = count_distribution(confidence)
            probability = distribution[query.number] if query.number < len(distribution) else 0.0
            records.append(dict(
                id=row["id"], image=row["image"], pair_id=row["pair_id"],
                color=query.subject.color, label=int(row["label"]), number=query.number,
                predicted_mean=float(confidence.sum()), probability=float(probability),
                proposals=len(regions),
            ))
        pairs = defaultdict(list)
        absolute = {"all_objects": [], "color": []}
        for record in records:
            pairs[record["pair_id"]].append(record)
            if record["label"]:
                name = "color" if record["color"] else "all_objects"
                absolute[name].append(abs(record["predicted_mean"] - record["number"]))
        wrong = 0
        for pair in pairs.values():
            true, false = sorted(pair, key=lambda record: -record["label"])
            wrong += true["probability"] <= false["probability"]
        result = dict(
            mean_absolute_error={name: float(np.mean(values)) for name, values in absolute.items()},
            evaluated_pairs=len(pairs), wrong_pairs=wrong,
            runtime_seconds=round(perf_counter() - started, 2), records=records,
        )
        results[variant] = result
        print(variant, {name: value for name, value in result.items() if name != "records"}, flush=True)
    output.write_text(json.dumps(dict(
        selected_on="scene holdout inside train.csv", split_seed=748,
        fitting_scenes=len(fit_paths), held_out_scenes=len(holdout_paths), results=results,
    ), indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check(args.data_root, args.output)


if __name__ == "__main__":
    main()
