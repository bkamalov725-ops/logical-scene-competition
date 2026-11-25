"""Train an image-conditioned caption classifier on the competition data."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from catboost import CatBoostClassifier
import numpy as np
from scipy.special import expit
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.linear_model import LogisticRegression

from captions import ObjectFilter, parse_caption
from count_model import CountExpert, match_objects
from vision import SceneVision


CATEGORIES = (
    "attribute", "binding", "comparison", "counting", "negation",
    "position", "spatial", "spatial_counting", "spatial_negation",
)
ATTRIBUTES = ("color", "shape", "size", "material")


def read_split(root, split):
    with (root / f"{split}.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    images = {}
    for row in rows:
        row["scene"] = (split, row["image"])
        row["query"] = parse_caption(row["caption"], row["category"])
        images[row["scene"]] = root / split / row["image"]
    print(f"{split}: {len(rows)} captions, {len(images)} images, "
          f"{sum(row['query'] is None for row in rows)} unparsed", flush=True)
    return rows, images


def count_distribution(p):
    count = np.zeros(len(p) + 1)
    count[0] = 1.0
    for probability in p:
        count[1:] = count[1:] * (1 - probability) + count[:-1] * probability
        count[0] *= 1 - probability
    return count


def overlap_membership(objects, first, second):
    fields = {}
    for attribute in ATTRIBUTES:
        left, right = getattr(first, attribute), getattr(second, attribute)
        if left is not None and right is not None and left != right:
            return np.zeros(len(objects))
        fields[attribute] = left or right
    return match_objects(objects, ObjectFilter(**fields))


def at(values, index):
    return float(values[index]) if 0 <= index < len(values) else 0.0


def subject_features(p):
    ordered = np.sort(p)[::-1]
    return [p.sum(), (p * (1 - p)).sum(),
            at(ordered, 0), at(ordered, 1), at(ordered, 2), at(ordered, 3),
            (p > 0.25).sum(), (p > 0.5).sum(), (p > 0.75).sum()]


def geometry_coordinates(objects):
    return np.array([
        [obj.x, obj.y, obj.depth, obj.width, obj.height, (obj.x - 0.5) * obj.depth]
        for obj in objects
    ]).reshape(-1, 6)


def fit_spatial_axes(rows, scenes):
    data = {"horizontal": [], "depth": []}
    for row in rows:
        query = row["query"]
        if not query or query.category != "spatial":
            continue
        objects = scenes[row["scene"]]
        if len(objects) < 2:
            continue
        subject = match_objects(objects, query.subject)
        reference = match_objects(objects, query.reference)
        first, second = int(subject.argmax()), int(reference.argmax())
        if first == second or min(subject[first], reference[second]) < 0.6:
            continue
        if max(np.sort(subject)[-2], np.sort(reference)[-2]) > 0.30:
            continue
        coordinates = geometry_coordinates(objects)
        key = "horizontal" if query.relation in ("left", "right") else "depth"
        sign = 1 if query.relation in ("right", "front") else -1
        data[key].append((16 * sign * (coordinates[first] - coordinates[second]), int(row["label"])))

    axes = {}
    for key, samples in data.items():
        if len(samples) < 50:
            continue
        features, labels = zip(*samples)
        if len(set(labels)) == 2:
            classifier = LogisticRegression(C=2, fit_intercept=False)
            classifier.fit(features, labels)
            axes[key] = (16 * classifier.coef_[0])
    return axes


def predicate_features(objects, query, axes):
    x = np.array([obj.x for obj in objects])
    depth = np.array([obj.depth for obj in objects])
    subject = match_objects(objects, query.subject if query else None)
    reference = match_objects(objects, query.reference if query else None)
    count = count_distribution(subject)
    number = query.number if query and query.number is not None else 0
    relation = query.relation if query else None

    exists = 1.0 - count[0]
    ref_exists = 1.0 - count_distribution(reference)[0]
    both = exists * ref_exists
    overlap = np.zeros(len(objects))
    joint_exists = both
    if query and query.category in ("binding", "comparison"):
        overlap = overlap_membership(objects, query.subject, query.reference)
        neither = np.clip(1 - subject - reference + overlap, 0, 1)
        joint_exists = np.clip(exists + ref_exists - 1 + np.prod(neither), 0, 1)
    position = 0.0
    spatial = np.zeros((4, 4))
    if relation in ("left", "right", "front", "behind"):
        axis = x if relation in ("left", "right") else depth
        direction = 1 if relation in ("right", "front") else -1
        selected = np.clip(axis - 0.5, -0.5, 0.5) * direction
        position = 1.0 - np.prod(1.0 - subject * expit(30 * selected))
        distances = (axis[:, None] - axis[None, :]) * direction
        margins = [sharpness * distances for sharpness in (12, 35, 140)]
        axis_key = "horizontal" if relation in ("left", "right") else "depth"
        if axis_key in axes:
            fitted = geometry_coordinates(objects) @ axes[axis_key]
            margins.append((fitted[:, None] - fitted[None, :]) * direction)
        for i, margin in enumerate(margins):
            weights = expit(margin)
            np.fill_diagonal(weights, 0.0)
            for anchor, anchor_probability in enumerate(reference):
                if anchor_probability < 0.005:
                    continue
                membership = subject * weights[:, anchor]
                conditional = count_distribution(membership)
                values = (
                    1 - conditional[0], conditional[0],
                    at(conditional, number), membership.sum(),
                )
                spatial[i] += anchor_probability * np.asarray(values)
        spatial /= max(1.0, reference.sum())
    elif relation in ("center", "middle"):
        position = 1.0 - np.prod(1.0 - subject * np.exp(-((x - 0.5) / 0.12) ** 2))

    compare = [0.0, 0.0, 0.0]
    if query and query.category == "comparison":
        # Counts for two filters may share objects. Model each object's net
        # contribution to the signed difference before summing over objects.
        size = len(objects)
        difference = np.zeros(2 * size + 1)
        difference[size] = 1.0
        for p, q, joint in zip(subject, reference, overlap):
            positive = max(0.0, p - joint)
            negative = max(0.0, q - joint)
            updated = difference * (1 - positive - negative)
            updated[1:] += difference[:-1] * positive
            updated[:-1] += difference[1:] * negative
            difference = updated
        compare = [difference[size + 1:].sum(), difference[:size].sum(), difference[size]]

    return [
        len(objects), sum(obj.confidence for obj in objects),
        query is not None, bool(query and query.negated), number,
        *subject_features(subject), *subject_features(reference),
        *[at(count, k) for k in range(12)],
        *[at(count, number + offset) for offset in (-2, -1, 0, 1, 2)],
        count[:number].sum(), count[number + 1:].sum(),
        exists, both, joint_exists, position, *spatial.ravel(), *compare,
        *[bool(query and query.comparison == op) for op in ("gt", "lt", "eq")],
        *[relation == op for op in ("left", "right", "front", "behind", "center", "middle")],
        *[bool(query and getattr(query.subject, attribute, None)) for attribute in ATTRIBUTES],
        *[bool(query and getattr(query.reference, attribute, None)) for attribute in ATTRIBUTES],
    ]


def twin_map(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["scene"], row["category"]].append(i)
    twins = {}
    for group in groups.values():
        if len(group) != 2:
            continue
        a, b = group
        first, second = (rows[i].get("pair_id") for i in group)
        if (first or second) and first != second:
            continue
        if rows[a]["caption"] == rows[b]["caption"]:
            continue
        twins[a] = b
        twins[b] = a
    return twins


def featurize(rows, scenes, axes):
    raw = np.asarray([
        predicate_features(scenes[row["scene"]], row["query"], axes) for row in rows
    ], dtype=np.float32)
    twins = twin_map(rows)
    delta = np.zeros_like(raw)
    for index, twin in twins.items():
        delta[index] = raw[index] - raw[twin]
    categories = np.asarray([
        [row["category"] == name for name in CATEGORIES] for row in rows
    ], dtype=np.float32)
    return np.column_stack((raw, delta, categories)), twins


def symmetrize(logits, twins):
    result = logits.copy()
    for first, second in twins.items():
        result[first] = (logits[first] - logits[second]) / 2
    return result


def describe_scores(labels, categories, scores):
    for name in ("all", *CATEGORIES):
        mask = categories == name if name != "all" else np.ones(len(labels), dtype=bool)
        if len(set(labels[mask])) == 2:
            print(f"{name:18} AUC {roc_auc_score(labels[mask], scores[mask]):.5f} "
                  f"accuracy {accuracy_score(labels[mask], scores[mask] > 0):.5f}")


def blend_count(base, expert, weight):
    reliable = np.isfinite(expert)
    output = base.copy()
    output[reliable] += weight * (expert[reliable] - output[reliable])
    return output


def export_predictions(path, rows, logits, sample_path=None):
    scores = {row["id"]: score for row, score in zip(rows, expit(logits))}
    ids = [row["id"] for row in rows]
    fields = ["id", "label"]
    if sample_path:
        with sample_path.open(encoding="utf-8-sig", newline="") as file:
            sample = csv.DictReader(file)
            fields = sample.fieldnames
            ids = [row["id"] for row in sample]
        if fields not in (["id", "label"], ["id", "target"]):
            raise ValueError(f"Unexpected sample submission columns: {fields}")
    if len(rows) != len(scores) or len(ids) != len(scores) or set(ids) != scores.keys():
        raise ValueError("Predicted sample IDs do not match")
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite predictions")
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows((key, f"{scores[key]:.12g}") for key in ids)
    temporary.replace(path)


def run(root, output, predict=False, fit_all=False, iterations=430, count_weight=0.0,
        evaluate_count=False):
    started = perf_counter()
    train, train_paths = read_split(root, "train")
    if predict and fit_all:
        extra, extra_paths = read_split(root, "val")
        train.extend(extra)
        train_paths.update(extra_paths)
    target, target_paths = read_split(root, "test" if predict else "val")

    supervision = defaultdict(list)
    for row in train:
        if row["query"] is not None:
            supervision[row["scene"]].append((row["query"], int(row["label"])))
    vision = SceneVision()
    vision.fit(train_paths, supervision)
    print(f"Vision fit: {perf_counter() - started:.1f}s", flush=True)
    train_scenes = vision.transform(train_paths)
    target_scenes = vision.transform(target_paths)
    print(f"Images encoded: {perf_counter() - started:.1f}s", flush=True)

    axes = fit_spatial_axes(train, train_scenes)
    train_x, _ = featurize(train, train_scenes, axes)
    target_x, twins = featurize(target, target_scenes, axes)
    model = CatBoostClassifier(
        iterations=iterations, depth=6, learning_rate=0.06,
        l2_leaf_reg=6, random_seed=42, thread_count=6,
        verbose=False, allow_writing_files=False,
    )
    model.fit(train_x, [int(row["label"]) for row in train])
    paired = symmetrize(model.predict(target_x, prediction_type="RawFormulaVal"), twins)
    cats = np.array([row["category"] for row in target])
    selected = paired
    expert = None
    if count_weight or evaluate_count:
        count_model = CountExpert().fit(train, train_scenes)
        expert = symmetrize(count_model.predict_logits(target, target_scenes), twins)
        selected = blend_count(paired, expert, count_weight)
    if not predict:
        labels = np.array([int(row["label"]) for row in target])
        if evaluate_count:
            weights = (0.0, 0.15, 0.30, 0.45, 0.60, 1.0)
            for weight in weights:
                candidates = blend_count(paired, expert, weight)
                scores = [f"all={roc_auc_score(labels, candidates):.5f}"]
                for key in ("counting", "spatial_counting", "comparison"):
                    mask = cats == key
                    scores.append(f"{key}={roc_auc_score(labels[mask], candidates[mask]):.5f}")
                print(f"count weight {weight:.2f} " + " ".join(scores), flush=True)
        describe_scores(labels, cats, selected)
    export_predictions(output, target, selected, root / "sample_submission.csv" if predict else None)
    print(f"Wrote {len(target)} scores to {output} in {perf_counter() - started:.1f}s", flush=True)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("data_root", type=Path)
    args.add_argument("--output", type=Path, default=Path("validation_predictions.csv"))
    args.add_argument("--predict", action="store_true", help="Predict the unlabelled test split")
    args.add_argument("--fit-all", action="store_true", help="Fit train+val with --predict")
    args.add_argument("--iterations", type=int, default=430)
    args.add_argument("--count-weight", type=float, default=0.0)
    args.add_argument("--evaluate-count", action="store_true", help="Compare count blends on validation")
    options = args.parse_args()
    if options.fit_all and not options.predict:
        args.error("--fit-all requires --predict")
    if not 0 <= options.count_weight <= 1 or options.predict and options.evaluate_count:
        args.error("Use a count weight in [0,1] and evaluate blends only on validation")
    run(options.data_root, options.output, options.predict, options.fit_all, options.iterations,
        options.count_weight, options.evaluate_count)


if __name__ == "__main__":
    main()
