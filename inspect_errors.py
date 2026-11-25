"""Inspect supplied labeled validation errors and image-region proposals."""

import argparse
import base64
import csv
import json
from pathlib import Path

from solve import read_split
from vision import SceneVision


def inspect(root, review_path, output):
    _, training_paths = read_split(root, "train")
    with review_path.open(encoding="utf-8", newline="") as stream:
        mistakes = [row for row in csv.DictReader(stream) if row["outcome"] == "wrong"]
    paths = {row["image"]: root / "val" / row["image"] for row in mistakes}
    views = {}
    for variant, seed, maximum in (("recall", 42, 18), ("texture", 243, 18), ("occlusion", 42, 22)):
        detector = SceneVision(seed=seed, variant=variant, max_regions=maximum, workers=3)
        detector.fit(training_paths)
        regions = detector._extract_all(paths)
        views[variant] = {
            image: [
                dict(bounds=[int(value) for value in item.bounds],
                     color=max(item.detection.color, key=item.detection.color.get),
                     raw_confidence=round(item.detection.confidence, 4),
                     area=int(item.features[0]))
                for item in proposals
            ]
            for image, proposals in regions.items()
        }
    records = []
    for row in mistakes:
        image = row["image"]
        records.append(dict(
            image=image, category=row["category"], pair_id=row["pair_id"],
            true_caption=row["true_caption"], false_caption=row["false_caption"],
            true_score=float(row["true_score"]), false_score=float(row["false_score"]),
            photo="data:image/jpeg;base64," + base64.b64encode(paths[image].read_bytes()).decode("ascii"),
            views={variant: images[image] for variant, images in views.items()},
        ))
    output.write_text(json.dumps(records, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {len(records)} validation mistakes, {len(paths)} images, {output.stat().st_size} bytes")
    for image in ("23629.jpg", "54204.jpg", "27268.jpg", "71491.jpg", "95631.jpg",
                  "25002.jpg", "34331.jpg", "52310.jpg", "77506.jpg", "58281.jpg"):
        print(image, {variant: len(images[image]) for variant, images in views.items() if image in images})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("review_csv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inspect(args.data_root, args.review_csv, args.output)


if __name__ == "__main__":
    main()
