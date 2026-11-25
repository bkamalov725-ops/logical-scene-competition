"""Run every packaged cell on small real data, including search and instance replay."""

import argparse
import csv
import json
import os
from pathlib import Path
from pprint import pformat
import shutil
import subprocess
import sys

from IPython.core.interactiveshell import InteractiveShell
import nbformat
from traitlets.config import Config

from build_notebook import build_notebook


def main(errors=False, reuse_search=False):
    if errors:
        from error_reference import CONFIG
    else:
        from instance_reference import CONFIG
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    os.environ["PYTHONIOENCODING"] = "utf-8"
    source = Path(__file__).resolve().parent
    work = source.parent / "tmp" / ("logical_shape_logic_smoke" if errors else "logical_instance_smoke")
    work.mkdir(parents=True, exist_ok=True)
    data = work / "data"
    for split, limit in (("train", 160), ("val", 32), ("test", 32)):
        folder = data / split
        folder.mkdir(parents=True, exist_ok=True)
        with (source / "data" / f"{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        images = set(list(dict.fromkeys(row["image"] for row in rows))[:limit])
        selected = [row for row in rows if row["image"] in images]
        with (data / f"{split}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(selected)
        for name in images:
            shutil.copyfile(source / "data" / split / name, folder / name)
        if split == "test":
            with (data / "sample_submission.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("id", "label"))
                writer.writerows((row["id"], "0.5") for row in selected)

    reference = json.loads(json.dumps(CONFIG))
    reference["final_backend"] = "cpu"
    for branch in reference["branches"]:
        branch["vision"].update(cnn_epochs=2, cnn_width=8)
        if branch["vision"].get("encoder") == "instance":
            branch["vision"].update(instance_epochs=2, instance_samples=128, instance_width=8,
                                    instance_side=64, instance_batch_size=16)
        for model in branch["classifiers"]:
            model.update(iterations=12, depth=3)
    document = build_notebook(source, instances=not errors, errors=errors, hours=0.5, search_backend="cpu")
    for cell in document["cells"]:
        text = "".join(cell["source"])
        if cell["id"] == "configuration":
            text = text.replace("FINAL_BACKEND = 'gpu'", "FINAL_BACKEND = 'cpu'")
        elif cell["id"] == ("error_reference" if errors else "instance_reference"):
            filename = cell["id"] + ".py"
            text = f"%%writefile _logical_scene_source/{filename}\nCONFIG = " + pformat(reference) + "\n"
        elif cell["id"] == "experiment":
            for before, after in (
                ("cnn_epochs=28", "cnn_epochs=2"), ("cnn_width=24", "cnn_width=8"),
                ("instance_epochs=20", "instance_epochs=2"), ("instance_samples=6144", "instance_samples=128"),
                ("instance_width=16", "instance_width=8"), ("instance_side=80", "instance_side=64"),
                ("instance_batch_size=128", "instance_batch_size=16"),
                ("(1, False, 6)", "(1, False, 1)"),
                ("(1, True, 6)", "(1, True, 1)"),
                ("(0, True, 6)", "(0, True, 1)"),
            ):
                text = text.replace(before, after)
        cell["source"] = text.splitlines(keepends=True)
    nbformat.validate(nbformat.from_dict(document))
    (work / "smoke.ipynb").write_text(json.dumps(document), encoding="utf-8")
    os.chdir(work)
    configuration = Config()
    configuration.HistoryManager.hist_file = ":memory:"
    shell = InteractiveShell.instance(config=configuration)
    for cell in document["cells"]:
        if reuse_search and cell["id"] in {"run", "results"}:
            continue
        if cell["cell_type"] == "code":
            result = shell.run_cell("".join(cell["source"]))
            if result.error_before_exec or result.error_in_exec:
                raise RuntimeError(f"Notebook cell {cell['id']} failed")
    progress = json.loads(Path("experiment_results/experiment_progress.json").read_text())
    assert progress["status"] == "complete", progress
    assert any(branch["vision"]["encoder"] == "instance"
               for candidate in progress["candidates"] for branch in candidate["branches"])
    if errors:
        seen = {(branch["vision"].get("cnn_hard_views", False), branch["vision"].get("cnn_logic_epochs", 0))
                for candidate in progress["candidates"] for branch in candidate["branches"]}
        assert {(False, 0), (True, 0), (False, 1), (True, 1)} <= seen, seen

    # Force a learned-instance branch through validation and final replay even
    # when the tiny search correctly prefers the baseline after two CNN epochs.
    forced = json.loads(json.dumps(reference["branches"][0]))
    forced["weight"] = 1.
    forced["vision"].update(
        encoder="instance", variant="recall", augmentation="none", cnn_contact=False,
        cnn_geometry=True, instance_epochs=2, instance_samples=128, instance_width=8,
        instance_side=64, instance_batch_size=16, instance_threshold=0.65,
    )
    if errors:
        forced["vision"].update(cnn_hard_views=True, cnn_logic_epochs=1)
    output = Path("forced_instance")
    output.mkdir(exist_ok=True)
    config_path = output / "selected_config.json"
    config_path.write_text(json.dumps(dict(branches=[forced], final_backend="cpu")))
    command = [
        sys.executable, "-B", "-u", "_logical_scene_source/experiment.py", str(data),
        "--output-dir", str(output), "--config", str(config_path), "--threads", "3",
        "--submission-file", str(output / "final_submission.csv"),
    ]
    subprocess.run([*command, "--phase", "validate"], check=True)
    subprocess.run([*command, "--mode", "recover", "--budget-minutes", "10"], check=True)
    for directory in (Path("."), output):
        with (directory / "final_submission.csv").open(newline="") as stream:
            predictions = list(csv.DictReader(stream))
        with (data / "sample_submission.csv").open(newline="") as stream:
            expected = list(csv.DictReader(stream))
        assert [row["id"] for row in predictions] == [row["id"] for row in expected]
        assert all(0 <= float(row["label"]) <= 1 for row in predictions)
    diagnostics = json.loads((output / "instance_submission_branch_01.json").read_text())
    assert diagnostics["splitter_training"]["source_scenes_disjoint"]
    assert diagnostics["splitter_training"]["training"]["same_color_multiple"] > 0
    if errors:
        assert diagnostics["object_views"]["isolated_examples"] > 0, diagnostics
        assert diagnostics["object_views"]["occluded_examples"] > 0, diagnostics
        assert len(diagnostics["scene_cnn"]["epochs"]) == 1, diagnostics
        regions = json.loads((output / "validation_objects_branch_01.json").read_text())
        assert len(regions["images"]) == 32
        assert all(set(item["shape"]) == {"cube", "sphere", "cylinder"}
                   for objects in regions["images"].values() for item in objects)
    before = (output / "final_submission.csv").read_bytes()
    subprocess.run([*command, "--mode", "recover", "--budget-minutes", "10"], check=True)
    assert (output / "final_submission.csv").read_bytes() == before
    assert json.loads((output / "submission_run.json").read_text())["branches_restored"] == 1
    print("SHAPE LOGIC" if errors else "INSTANCE", "SMOKE PASSED:",
          "previous search inspected; current packaged validation, final CSV and checkpoint resume" if reuse_search else
          "search, official val, final CSV, forced instance replay and checkpoint resume")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--errors", action="store_true")
    parser.add_argument("--reuse-search", action="store_true", help="Inspect the existing completed search and test current packaged replay")
    options = parser.parse_args()
    main(errors=options.errors, reuse_search=options.reuse_search)
