"""Regression checks for preserving expensive work after a failed final replay."""

import argparse
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nbformat
import numpy as np

import build_notebook
import experiment
from replay_cache import load_checkpoint, save_checkpoint
from solve import export_predictions


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.output = self.root / "results"
        self.output.mkdir()
        self.config = {
            "final_backend": "cpu",
            "branches": [
                {"vision": {"seed": seed, "refine_strength": 0},
                 "classifiers": [{}], "count_weights": {}, "weight": 0.5}
                for seed in (42, 243)
            ],
        }
        self.config_path = self.output / "selected_config.json"
        self.config_path.write_text(json.dumps(self.config), encoding="utf-8")
        self.args = argparse.Namespace(
            data_root=self.root, output=self.output, config=self.config_path,
            submission_file=self.root / "final_submission.csv", phase="submission",
            threads=1, mode="recover", budget_minutes=600, submission_deadline=None,
            reserve_minutes=90, test_reserve_minutes=48, split_seed=748,
            final_backend="cpu",
        )
        (self.root / "scene.jpg").write_bytes(b"image content used in the cache signature")
        (self.root / "sample_submission.csv").write_text("id,label\ntest0,0\ntest1,0\n")

    def tearDown(self):
        self.temporary.cleanup()

    def test_progress_write_retries_transient_windows_sharing_violation(self):
        original_replace = Path.replace
        calls = []

        def intermittently_locked(path, target):
            calls.append((path, target))
            if len(calls) <= 2:
                raise PermissionError("Simulated Windows reader sharing violation")
            return original_replace(path, target)

        target = self.output / "progress.json"
        target.write_text('{"status":"previous"}', encoding="utf-8")
        with patch.object(Path, "replace", intermittently_locked), patch.object(experiment, "sleep"):
            experiment._write_json(target, {"status": "complete"})
        self.assertEqual(len(calls), 3)
        self.assertEqual(json.loads(target.read_text()), {"status": "complete"})
        self.assertFalse(target.with_suffix(".tmp").exists())

    def rows(self, root, split):
        rows = [
            {"id": f"{split}{index}", "scene": (split, "scene.jpg"),
             "category": "attribute", "label": str(index)}
            for index in range(2)
        ]
        return rows, {(split, "scene.jpg"): root / "scene.jpg"}

    def test_completed_branch_survives_failure_and_is_skipped_on_resume(self):
        seeds = []

        def encode(*arguments):
            seed = arguments[3]["seed"]
            seeds.append(seed)
            if seed == 243:
                raise RuntimeError("Simulated interruption during second branch")
            return {}, {}

        def prepare(*arguments):
            return np.zeros((4, 1)), np.zeros((2, 1)), [], np.full(2, np.nan)

        with (patch.object(experiment, "read_split", side_effect=self.rows),
              patch.object(experiment, "_encode", side_effect=encode),
              patch.object(experiment, "_prepare", side_effect=prepare),
              patch.object(experiment, "_fit_predict", return_value=(np.array([-2., 2.]), 0.0)),
              redirect_stdout(StringIO())):
            with self.assertRaisesRegex(RuntimeError, "Simulated interruption"):
                experiment._replay(self.args)
        self.assertEqual(seeds, [42, 243])
        self.assertEqual(len(list((self.output / "replay_submission").glob("*.npz"))), 1)
        self.assertFalse(self.args.submission_file.exists())

        with (patch.object(experiment, "read_split", side_effect=self.rows),
              patch.object(experiment, "_encode", return_value=({}, {})) as encoder,
              patch.object(experiment, "_prepare", side_effect=prepare),
              patch.object(experiment, "_fit_predict", return_value=(np.array([-4., 4.]), 0.0)),
              redirect_stdout(StringIO())):
            experiment._replay(self.args)
        self.assertEqual(encoder.call_count, 1)
        self.assertEqual(encoder.call_args.args[3]["seed"], 243)
        run = json.loads((self.output / "submission_run.json").read_text())
        self.assertEqual(run["branches_restored"], 1)
        first_csv = self.args.submission_file.read_bytes()
        with self.args.submission_file.open(newline="") as stream:
            scores = [float(row["label"]) for row in csv.DictReader(stream)]
        np.testing.assert_allclose(scores, [1 / (1 + np.exp(3)), 1 / (1 + np.exp(-3))])

        with (patch.object(experiment, "read_split", side_effect=self.rows),
              patch.object(experiment, "_encode", side_effect=AssertionError("Must use both checkpoints")),
              redirect_stdout(StringIO())):
            experiment._replay(self.args)
        self.assertEqual(self.args.submission_file.read_bytes(), first_csv)
        self.assertEqual(json.loads((self.output / "submission_run.json").read_text())["branches_restored"], 2)

        (self.root / "scene.jpg").write_bytes(b"changed image")
        with (patch.object(experiment, "read_split", side_effect=self.rows),
              patch.object(experiment, "_encode", side_effect=RuntimeError("Input changed")),
              redirect_stdout(StringIO())):
            with self.assertRaisesRegex(RuntimeError, "Input changed"):
                experiment._replay(self.args)

    def test_checkpoint_rejects_mismatched_ids_fingerprints_and_corruption(self):
        path = self.root / "checkpoint.npz"
        save_checkpoint(path, "fingerprint", ["a", "b"], [-1, 1])
        self.assertIsNone(load_checkpoint(path, "other", ["a", "b"]))
        self.assertIsNone(load_checkpoint(path, "fingerprint", ["b", "a"]))
        np.testing.assert_array_equal(load_checkpoint(path, "fingerprint", ["a", "b"]), [-1, 1])
        path.write_bytes(b"incomplete write")
        self.assertIsNone(load_checkpoint(path, "fingerprint", ["a", "b"]))

    def test_recover_only_predicts_with_research_budget(self):
        with (patch.object(experiment, "perf_counter", side_effect=[100., 200.]),
              patch.object(experiment, "_export_notebooks") as package,
              patch.object(experiment, "_phase", return_value="complete") as phase,
              redirect_stdout(StringIO())):
            self.assertEqual(experiment._run(self.args), 0)
        package.assert_called_once_with(self.args)
        phase.assert_called_once_with(self.args, "submission", 36100.)

    def test_research_final_phase_uses_remaining_global_budget(self):
        self.args.mode = "experiment"

        def phase(args, name, deadline):
            if name == "select":
                self.config_path.write_text(json.dumps(self.config), encoding="utf-8")
            return "complete"

        with (patch.object(experiment, "perf_counter", side_effect=[100., 200.]),
              patch.object(experiment, "_export_notebooks"),
              patch.object(experiment, "_phase", side_effect=phase) as runner,
              redirect_stdout(StringIO())):
            self.assertEqual(experiment._run(self.args), 0)
        self.assertEqual(runner.call_args_list[-1].args, (self.args, "submission", 36100.))

    def test_invalid_export_preserves_existing_csv(self):
        self.args.submission_file.write_text("old complete result")
        with self.assertRaises(ValueError):
            export_predictions(self.args.submission_file, [{"id": "a"}], [np.nan])
        self.assertEqual(self.args.submission_file.read_text(), "old complete result")

    def test_packaged_recovery_is_valid_and_embeds_the_selected_configuration(self):
        source = Path(build_notebook.__file__).resolve().parent
        document = build_notebook.build_notebook(source, locked_config=self.config, recovery=True, hours=3)
        nbformat.validate(nbformat.from_dict(document))
        namespace = {}
        exec("".join(document["cells"][1]["source"]), namespace)
        self.assertEqual(namespace["MODE"], "recover")
        self.assertEqual(namespace["LOCKED_CONFIG"], self.config)
        self.assertEqual(namespace["MAX_HOURS"], 3)
        for cell in document["cells"]:
            if cell["cell_type"] != "code":
                continue
            code = "".join(cell["source"])
            if code.startswith("%%writefile"):
                code = code.split("\n", 1)[1]
            compile(code, cell["id"], "exec")


if __name__ == "__main__":
    unittest.main()
