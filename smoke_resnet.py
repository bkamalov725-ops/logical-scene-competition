"""Execute all new notebook cells on reduced real data; not a performance benchmark."""

import csv
from contextlib import redirect_stdout
import copy
import json
import os
from pathlib import Path
from pprint import pformat
import shutil
import subprocess
import sys
from time import perf_counter

from IPython.core.interactiveshell import InteractiveShell
import nbformat
from traitlets.config import Config

from build_notebook import build_notebook
from error_reference import CONFIG


def main():
    started = perf_counter()
    source = Path(__file__).resolve().parent
    work = source.parent / "tmp/logical_resnet_smoke"
    data = work / "data"
    for split, limit in (("train", 64), ("val", 12), ("test", 12)):
        folder = data / split
        folder.mkdir(parents=True, exist_ok=True)
        with (source / "data" / f"{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        names = set(list(dict.fromkeys(row["image"] for row in rows))[:limit])
        selected = [row for row in rows if row["image"] in names]
        with (data / f"{split}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(selected)
        for name in names:
            shutil.copyfile(source / "data" / split / name, folder / name)
        if split == "test":
            with (data / "sample_submission.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("id", "label"))
                writer.writerows((row["id"], "0.5") for row in selected)

    reference = copy.deepcopy(CONFIG)
    reference["final_backend"] = "cpu"
    for branch in reference["branches"]:
        branch["vision"].update(cnn_epochs=1, cnn_width=8, cnn_batch_size=16)
        if branch["vision"]["encoder"] == "instance":
            branch["vision"].update(instance_epochs=1, instance_samples=64, instance_width=8,
                                    instance_side=48, instance_batch_size=16)
        for classifier in branch["classifiers"]:
            classifier.update(iterations=12, depth=3)
    document = build_notebook(source, resnet=True, hours=.5, search_backend="cpu")
    for cell in document["cells"]:
        text = "".join(cell["source"])
        if cell["id"] == "configuration":
            text = text.replace("FINAL_BACKEND = 'gpu'", "FINAL_BACKEND = 'cpu'")
        elif cell["id"] == "error_reference":
            text = "%%writefile _logical_scene_source/error_reference.py\nCONFIG = " + pformat(reference) + "\n"
        elif cell["id"] == "experiment":
            text = text.replace("cnn_batch_size=96", "cnn_batch_size=16")
        cell["source"] = text.splitlines(keepends=True)
    nbformat.validate(nbformat.from_dict(document))
    (work / "smoke.ipynb").write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    os.environ.update(PYTHONHASHSEED="42", PYTHONIOENCODING="utf-8",
                      OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    os.chdir(work)
    configuration = Config()
    configuration.HistoryManager.hist_file = ":memory:"
    shell = InteractiveShell.instance(config=configuration)
    for cell in document["cells"]:
        if cell["cell_type"] == "code":
            print(f"RUN {cell['id']}", flush=True)
            result = shell.run_cell("".join(cell["source"]))
            if result.error_before_exec or result.error_in_exec:
                raise RuntimeError(f"Notebook cell {cell['id']} failed")
    progress = json.loads(Path("experiment_results/experiment_progress.json").read_text())
    assert progress["status"] == "complete", progress
    seen = {(branch["vision"]["variant"], branch["vision"].get("cnn_backbone", "compact"))
            for candidate in progress["candidates"] for branch in candidate["branches"]}
    assert {(variant, backbone) for variant in ("recall", "occlusion")
            for backbone in ("compact", "resnet18")} <= seen, seen
    assert "reference_roc_auc" in progress

    # Force a ResNet replay even when a one-epoch search prefers the compact CNN.
    forced = copy.deepcopy(reference["branches"][1])
    forced["weight"] = 1.
    forced["vision"].update(cnn_backbone="resnet18", cnn_geometry=True,
                            cnn_batch_size=16, cnn_lr=.0008, augmentation="none")
    output = Path("forced_resnet")
    output.mkdir(exist_ok=True)
    config = output / "selected_config.json"
    config.write_text(json.dumps(dict(branches=[forced], final_backend="cpu")), encoding="utf-8")
    base = [
        sys.executable, "-B", "-u", "_logical_scene_source/experiment.py", str(data),
        "--output-dir", str(output), "--config", str(config), "--threads", "2",
        "--submission-file", str(output / "final_submission.csv"),
    ]
    subprocess.run([*base, "--phase", "validate"], check=True)
    subprocess.run([*base, "--mode", "recover", "--budget-minutes", "12"], check=True)
    before = (output / "final_submission.csv").read_bytes()
    subprocess.run([*base, "--mode", "recover", "--budget-minutes", "12"], check=True)
    assert (output / "final_submission.csv").read_bytes() == before
    assert json.loads((output / "submission_run.json").read_text())["branches_restored"] == 1
    with (output / "final_submission.csv").open(newline="") as stream:
        predictions = list(csv.DictReader(stream))
    with (data / "sample_submission.csv").open(newline="") as stream:
        expected = list(csv.DictReader(stream))
    assert [row["id"] for row in predictions] == [row["id"] for row in expected]
    assert all(0 <= float(row["label"]) <= 1 for row in predictions)
    report = dict(status="passed", engineering_smoke_only=True, train_scenes=64,
                  validation_scenes=12, test_scenes=12, cnn_epochs=1,
                  search_views=sorted(map(list, seen)), prediction_rows=len(predictions),
                  real_resnet_used=True, resnet_checkpoint_restored=True,
                  runtime_seconds=round(perf_counter() - started, 2))
    (source / "resnet_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("RESNET PIPELINE VERIFIED", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
