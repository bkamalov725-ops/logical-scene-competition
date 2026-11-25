"""Reconstruct and diagnose validation predictions of the public-0.99773 blend."""

from collections import Counter, defaultdict
import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from captions import parse_caption
from diagnose_validation import auc_by_category, load_samples, pair_diagnostics


def main():
    root = Path(__file__).resolve().parent
    output = root / "results_best_0_99773"
    output.mkdir(exist_ok=True)
    sources = [
        root / "results_kaggle_20261118_cnn/official_validation_predictions.csv",
        root / "results_kaggle_370969653/official_validation_predictions.csv",
        root / "results_kaggle_e28a2d983d/experiment_results/official_validation_predictions.csv",
    ]
    samples = [load_samples(root / "data/val.csv", path, None)[0] for path in sources]
    identifiers = [item.sample_id for item in samples[0]]
    assert all([item.sample_id for item in group] == identifiers for group in samples)
    logits = [logit(np.clip([item.score for item in group], 1e-12, 1 - 1e-12)) for group in samples]
    scores = 0.25 * logits[0] + 0.25 * logits[1] + 0.50 * logits[2]
    probabilities = expit(scores)
    combined = [replace(item, score=float(value)) for item, value in zip(samples[0], probabilities)]
    overall, categories, matrix = auc_by_category(combined)
    assert abs(overall["roc_auc"] - 0.9967427777777778) < 1e-12
    pairs, review = pair_diagnostics(combined)
    with (output / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "label"))
        writer.writerows((key, f"{value:.15g}") for key, value in zip(identifiers, probabilities))
    subgroup = defaultdict(lambda: {"pairs": 0, "errors": 0, "error_images": []})
    by_id = {key: index for index, key in enumerate(identifiers)}
    for row in review:
        query = parse_caption(row["true_caption"], row["category"])
        if row["category"] == "counting":
            fields = [name for name in ("color", "shape", "size", "material") if getattr(query.subject, name)]
            group = "+".join(fields) or "all_objects"
            item = subgroup[group]
            item["pairs"] += 1
            if row["outcome"] == "wrong":
                item["errors"] += 1
                item["error_images"].append(row["image"])
        if row["outcome"] == "wrong":
            index = by_id[row["true_id"]]
            row["source_true_probabilities"] = [round(group[index].score, 6) for group in samples]
            row["descriptor"] = query.subject.__dict__ if query else None
            row["true_number"] = query.number if query else None
            false = parse_caption(row["false_caption"], row["category"])
            row["false_number"] = false.number if false else None
    wrong = [row for row in review if row["outcome"] == "wrong"]
    report = {
        "public_roc_auc_reported": 0.99773, "overall": overall,
        "by_category": categories, "ranking_matrix": matrix, "pairs": pairs,
        "count_subgroups": dict(subgroup),
        "wrong_pairs": wrong,
        "confidence_errors": {str(cutoff): sum(row["false_score"] >= cutoff for row in wrong)
                              for cutoff in (0.75, 0.9, 0.95, 0.99)},
        "input_scores": [str(path.relative_to(root)) for path in sources],
        "logit_weights": [0.25, 0.25, 0.5],
    }
    (output / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    columns = [key for key in wrong[0] if key not in {"descriptor", "source_true_probabilities"}]
    with (output / "errors.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(wrong)
    print("OVERALL", overall["roc_auc"], "wrong", len(wrong))
    for category in sorted(categories, key=lambda key: -categories[key]["attributed_inversion_weight"]):
        stats = categories[category]
        count = pairs["by_category"][category]
        print(category, f"errors {count['wrong']}/{count['pairs']}",
              f"AUC {stats['roc_auc']:.6f}, ranking loss share {100*stats['share_of_total_inversion_weight']:.1f}%")
    print("COUNT SUBGROUPS", json.dumps(dict(subgroup), ensure_ascii=False))
    print("CONFIDENT ERRORS", report["confidence_errors"])
    for row in wrong[:25]:
        print(json.dumps({key: row[key] for key in ("image", "category", "true_caption", "false_caption",
                                                  "true_score", "false_score", "source_true_probabilities")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
