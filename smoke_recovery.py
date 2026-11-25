"""Execute a packaged recovery notebook on a small copy of real competition scenes."""

import csv
import json
import os
from pathlib import Path
import shutil

from IPython.core.interactiveshell import InteractiveShell
import nbformat
from traitlets.config import Config

from build_notebook import build_notebook


def main():
    source = Path(__file__).resolve().parent
    work = source.parent / "tmp" / "logical_recovery_smoke"
    work.mkdir(parents=True, exist_ok=True)
    data = work / "data"
    for split, limit in (("train", 104), ("val", 32), ("test", 32)):
        folder = data / split
        folder.mkdir(parents=True, exist_ok=True)
        with (source / "data" / f"{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            rows = list(reader)
        images = list(dict.fromkeys(row["image"] for row in rows))[:limit]
        selected = set(images)
        rows = [row for row in rows if row["image"] in selected]
        with (data / f"{split}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        for name in images:
            shutil.copyfile(source / "data" / split / name, folder / name)
        if split == "test":
            with (data / "sample_submission.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("id", "label"))
                writer.writerows((row["id"], "0.5") for row in rows)

    chosen = json.loads((source / "results_kaggle_370969653" / "selected_config.json").read_text())
    chosen = {key: chosen[key] for key in ("branches", "final_backend")}
    chosen["final_backend"] = "cpu"
    for branch in chosen["branches"]:
        branch["vision"].update(cnn_epochs=2, cnn_width=8)
        for model in branch["classifiers"]:
            model.update(iterations=12, depth=3)
    document = build_notebook(source, locked_config=chosen, recovery=True, hours=3)
    nbformat.validate(nbformat.from_dict(document))
    (work / "smoke.ipynb").write_text(json.dumps(document), encoding="utf-8")
    os.chdir(work)
    shell_config = Config()
    shell_config.HistoryManager.hist_file = ":memory:"
    shell = InteractiveShell.instance(config=shell_config)
    for cell in document["cells"]:
        if cell["cell_type"] != "code":
            continue
        result = shell.run_cell("".join(cell["source"]))
        if result.error_before_exec or result.error_in_exec:
            raise RuntimeError(f"Notebook cell {cell['id']} failed")
    status = json.loads((work / "experiment_results" / "submission_run.json").read_text())
    assert status["branches_total"] == 2
    with (work / "final_submission.csv").open(newline="") as stream:
        predictions = list(csv.DictReader(stream))
    with (data / "test.csv").open(newline="") as stream:
        expected = list(csv.DictReader(stream))
    assert [row["id"] for row in predictions] == [row["id"] for row in expected]
    assert all(0 <= float(row["label"]) <= 1 for row in predictions)
    before = (work / "final_submission.csv").read_bytes()
    result = shell.run_cell("".join(next(cell for cell in document["cells"] if cell["id"] == "run")["source"]))
    assert not result.error_before_exec and not result.error_in_exec
    assert (work / "final_submission.csv").read_bytes() == before
    restored = json.loads((work / "experiment_results" / "submission_run.json").read_text())
    assert restored["branches_restored"] == 2
    print(f"SMOKE PASSED: {len(predictions)} predictions, both branches restored on second run")


if __name__ == "__main__":
    main()
