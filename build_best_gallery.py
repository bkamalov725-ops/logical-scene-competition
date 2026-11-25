"""Embed the current held-out error scenes in a compact conversation gallery."""

import base64
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    report = json.loads((root / "results_best_0_99773/audit.json").read_text(encoding="utf-8"))
    rows = []
    for row in report["wrong_pairs"]:
        rows.append({
            **{key: row[key] for key in ("pair_id", "image", "category", "true_caption", "false_caption",
                                        "true_score", "false_score", "source_true_probabilities")},
            "photo": "data:image/jpeg;base64," + base64.b64encode((root / "data/val" / row["image"]).read_bytes()).decode("ascii"),
        })
    template = (root / "best_error_gallery.html").read_text(encoding="utf-8")
    serialized = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    document = template.replace("__ERROR_DATA__", serialized)
    output = Path("C:/Users/bulki/.codex/visualizations/2026/11/17/01a1e92a-f7c1-78d0-86ae-24349ea590c2/validation-errors-0-99773.html")
    output.write_text(document, encoding="utf-8")
    assert output.stat().st_size < 1_000_000
    print(output, output.stat().st_size, "bytes", len(rows), "errors")


if __name__ == "__main__":
    main()
