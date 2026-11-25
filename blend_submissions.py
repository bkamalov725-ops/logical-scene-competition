"""Average two own models' logits and preserve the sample submission IDs."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path


EPSILON = 1e-12


def read_probabilities(path):
    scores = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["id", "label"]:
            raise ValueError(f"Expected id,label in {path}, received {reader.fieldnames}")
        for row in reader:
            identifier = (row.get("id") or "").strip()
            if None in row or not identifier or identifier in scores:
                raise ValueError(f"Invalid or duplicate sample ID at {path}:{reader.line_num}")
            score = float(row["label"])
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"Invalid probability for sample {identifier} in {path}")
            scores[identifier] = score
    if not scores:
        raise ValueError(f"No predictions in {path}")
    return scores


def blend(first_path, second_path, sample_path, output_path):
    inputs = (first_path, second_path, sample_path)
    if output_path.resolve() in {path.resolve() for path in inputs}:
        raise ValueError("Output must be distinct from the source files")
    first = read_probabilities(first_path)
    second = read_probabilities(second_path)
    expected = read_probabilities(sample_path)
    if first.keys() != expected.keys() or second.keys() != expected.keys():
        raise ValueError("Both prediction files must contain exactly the sample submission IDs")

    scores = {}
    clipped = [0, 0]
    for identifier in expected:
        probabilities = [first[identifier], second[identifier]]
        for index, probability in enumerate(probabilities):
            if probability < EPSILON or probability > 1 - EPSILON:
                clipped[index] += 1
        a, b = [min(1 - EPSILON, max(EPSILON, value)) for value in probabilities]
        mean_logit = 0.5 * (math.log(a) - math.log1p(-a) + math.log(b) - math.log1p(-b))
        scores[identifier] = 1 / (1 + math.exp(-mean_logit))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "label"))
        writer.writerows((identifier, f"{score:.15g}") for identifier, score in scores.items())
    temporary.replace(output_path)
    return {
        "method": "sigmoid(0.5 * logit(model_1) + 0.5 * logit(model_2))",
        "weights": [0.5, 0.5],
        "probability_clip": EPSILON,
        "clipped_input_rows": clipped,
        "rows": len(scores),
        "minimum": min(scores.values()),
        "maximum": max(scores.values()),
        "inputs": [
            {"path": str(path.resolve()), "sha256": sha256(path.read_bytes()).hexdigest()}
            for path in inputs
        ],
        "output_sha256": sha256(output_path.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_1", type=Path)
    parser.add_argument("model_2", type=Path)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = blend(args.model_1, args.model_2, args.sample, args.output)
    metadata = args.output.with_suffix(".json")
    if metadata.resolve() in {path.resolve() for path in (args.model_1, args.model_2, args.sample)}:
        raise ValueError("Metadata path must be distinct from the source files")
    metadata.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
