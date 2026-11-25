"""Audit scene-caption ROC-AUC and twin mistakes on labeled validation data."""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path


SCORE_COLUMNS = (
    "score", "prediction", "probability", "prob", "logit", "y_score",
    "pred", "predicted_probability", "target", "label",
)
PAIR_REVIEW_COLUMNS = (
    "pair_id", "category", "level", "image", "outcome", "score_margin",
    "true_id", "true_caption", "true_score", "false_id", "false_caption",
    "false_score",
)


@dataclass(frozen=True)
class Sample:
    sample_id: str
    image: str
    caption: str
    category: str
    label: int
    score: float
    pair_id: str
    level: str


def require_columns(reader, path, required):
    columns = reader.fieldnames or []
    if len(set(columns)) != len(columns):
        raise ValueError(f"{path} contains duplicate column names")
    missing = sorted(set(required) - set(columns))
    if missing:
        raise ValueError(f"{path} is missing columns {', '.join(missing)}")
    return columns


def read_predictions(path, score_column):
    predictions = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = require_columns(reader, path, ("id",))
        if score_column is None:
            recognized = [name for name in SCORE_COLUMNS if name in columns]
            if len(recognized) != 1:
                raise ValueError(
                    f"Specify --score-column for {path}. Available columns: "
                    f"{', '.join(columns)}"
                )
            score_column = recognized[0]
        if score_column not in columns or score_column == "id":
            raise ValueError(f"Invalid score column {score_column!r} in {path}")

        for row in reader:
            sample_id = (row["id"] or "").strip()
            if not sample_id or sample_id in predictions:
                raise ValueError(f"Missing or duplicate ID in {path} line {reader.line_num}")
            try:
                score = float(row[score_column])
            except (ValueError, TypeError):
                raise ValueError(f"Invalid score for ID {sample_id} in {path}") from None
            if not math.isfinite(score):
                raise ValueError(f"Non-finite score for ID {sample_id} in {path}")
            predictions[sample_id] = score
    return predictions, score_column


def load_samples(val_path, pred_path, score_column):
    predictions, score_column = read_predictions(pred_path, score_column)
    samples = []
    validation_ids = set()
    missing_count = 0
    with val_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = require_columns(reader, val_path, ("id", "image", "caption", "category", "label"))
        for row in reader:
            sample_id = (row["id"] or "").strip()
            if not sample_id or sample_id in validation_ids:
                raise ValueError(f"Missing or duplicate ID in {val_path} line {reader.line_num}")
            validation_ids.add(sample_id)
            category = (row["category"] or "").strip()
            if not category or row["label"] not in ("0", "1"):
                raise ValueError(f"Invalid category or binary label for ID {sample_id} in {val_path}")
            if sample_id not in predictions:
                missing_count += 1
                continue
            samples.append(
                Sample(
                    sample_id=sample_id,
                    image=row["image"] or "",
                    caption=row["caption"] or "",
                    category=category,
                    label=int(row["label"]),
                    score=predictions[sample_id],
                    pair_id=(row.get("pair_id") or "").strip(),
                    level=(row.get("level") or "").strip(),
                )
            )

    extra_count = len(predictions.keys() - validation_ids)
    if missing_count or extra_count:
        raise ValueError(
            f"Prediction IDs must match validation IDs. "
            f"Missing predictions: {missing_count}. Extra predictions: {extra_count}."
        )
    return samples, score_column, "pair_id" in columns


def summarize_auc(pos_count, neg_count, discordant, tied):
    comparisons = pos_count * neg_count
    loss = discordant + tied * 0.5
    return {
        "positive_rows": pos_count,
        "negative_rows": neg_count,
        "comparisons": comparisons,
        "discordant": discordant,
        "tied": tied,
        "inversion_weight": loss,
        "roc_auc": 1.0 - loss / comparisons if comparisons else None,
    }


def auc_by_category(samples):
    positive_scores = defaultdict(list)
    negative_scores = defaultdict(list)
    categories = sorted({sample.category for sample in samples})
    for sample in samples:
        scores = positive_scores if sample.label == 1 else negative_scores
        scores[sample.category].append(sample.score)
    pos_count = sum(map(len, positive_scores.values()))
    neg_count = sum(map(len, negative_scores.values()))
    if not pos_count or not neg_count:
        raise ValueError("ROC-AUC requires at least one positive and one negative validation label")

    for scores in negative_scores.values():
        scores.sort()
    matrix = {}
    for pos_category in categories:
        matrix[pos_category] = {}
        positives = positive_scores[pos_category]
        for neg_category in categories:
            negatives = negative_scores[neg_category]
            discordant = 0
            tied = 0
            for score in positives:
                equal_start = bisect_left(negatives, score)
                equal_end = bisect_right(negatives, score)
                discordant += len(negatives) - equal_end
                tied += equal_end - equal_start
            matrix[pos_category][neg_category] = summarize_auc(
                len(positives), len(negatives), discordant, tied
            )

    cells = [cell for row in matrix.values() for cell in row.values()]
    overall = summarize_auc(
        pos_count,
        neg_count,
        sum(cell["discordant"] for cell in cells),
        sum(cell["tied"] for cell in cells),
    )
    by_category = {}
    for category in categories:
        within = matrix[category][category]
        cross = sum(
            matrix[category][other]["inversion_weight"]
            + matrix[other][category]["inversion_weight"]
            for other in categories
            if other != category
        )
        # Split each cross-category inversion evenly between its two participants.
        attributed = within["inversion_weight"] + cross * 0.5
        total_loss = overall["inversion_weight"]
        by_category[category] = {
            **within,
            "cross_category_inversion_weight_involving_category": cross,
            "attributed_inversion_weight": attributed,
            "share_of_total_inversion_weight": attributed / total_loss if total_loss else 0.0,
            "contribution_to_one_minus_overall_auc": attributed / overall["comparisons"],
        }
    return overall, by_category, matrix


def pair_accuracy(rows):
    wrong = sum(row["outcome"] == "wrong" for row in rows)
    tied = sum(row["outcome"] == "tie" for row in rows)
    correct = len(rows) - wrong - tied
    return {
        "pairs": len(rows),
        "correct": correct,
        "wrong": wrong,
        "tied": tied,
        "accuracy": (correct + 0.5 * tied) / len(rows) if rows else None,
    }


def pair_diagnostics(samples):
    groups = defaultdict(list)
    for sample in samples:
        if sample.pair_id:
            groups[sample.pair_id].append(sample)
    by_category = defaultdict(list)
    review_rows = []
    invalid_groups = 0
    for pair_id, group in groups.items():
        if len(group) != 2:
            invalid_groups += 1
            continue
        negative, positive = sorted(group, key=lambda sample: sample.label)
        if (
            negative.label == positive.label
            or negative.category != positive.category
            or negative.image != positive.image
        ):
            invalid_groups += 1
            continue
        margin = positive.score - negative.score
        if margin > 0:
            outcome = "correct"
        elif margin < 0:
            outcome = "wrong"
        else:
            outcome = "tie"
        row = {
            "pair_id": pair_id,
            "category": positive.category,
            "level": positive.level,
            "image": positive.image,
            "outcome": outcome,
            "score_margin": margin,
            "true_id": positive.sample_id,
            "true_caption": positive.caption,
            "true_score": positive.score,
            "false_id": negative.sample_id,
            "false_caption": negative.caption,
            "false_score": negative.score,
        }
        by_category[positive.category].append(row)
        review_rows.append(row)
    summary = {
        **pair_accuracy(review_rows),
        "invalid_pair_groups": invalid_groups,
        "rows_without_pair_id": sum(not sample.pair_id for sample in samples),
        "by_category": {
            category: pair_accuracy(rows)
            for category, rows in sorted(by_category.items())
        },
    }
    review_rows.sort(key=lambda row: (row["score_margin"], row["pair_id"]))
    return summary, review_rows


def write_review_csv(path, rows, limit):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAIR_REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerows(rows[:limit])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation_csv", type=Path)
    parser.add_argument("predictions_csv", type=Path)
    parser.add_argument("--score-column", help="Column whose higher score means more likely true")
    parser.add_argument("--json", type=Path, help="Write the report to a file instead of stdout")
    parser.add_argument("--review-csv", type=Path, help="Export twins ordered by true minus false score")
    parser.add_argument("--review-limit", type=int, default=100, help="Maximum exported pairs (default 100)")
    args = parser.parse_args()
    if args.review_limit < 1:
        parser.error("--review-limit must be positive")

    try:
        inputs = {args.validation_csv.resolve(), args.predictions_csv.resolve()}
        outputs = [path.resolve() for path in (args.json, args.review_csv) if path is not None]
        if len(set(outputs)) != len(outputs) or not inputs.isdisjoint(outputs):
            raise ValueError("Input and output paths must be distinct")
        samples, score_column, has_pairs = load_samples(
            args.validation_csv, args.predictions_csv, args.score_column
        )
        overall, categories, matrix = auc_by_category(samples)
        pair_summary, review_rows = pair_diagnostics(samples) if has_pairs else (None, [])
        report = {
            "score_column": score_column,
            "overall": overall,
            "by_category": categories,
            "by_positive_then_negative_category": matrix,
            "twin_pairs": pair_summary,
        }
        if args.review_csv is not None:
            write_review_csv(args.review_csv, review_rows, args.review_limit)
        encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        if args.json is None:
            print(encoded)
        else:
            args.json.write_text(encoded + "\n", encoding="utf-8")
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
