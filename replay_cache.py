"""Atomic branch checkpoints for interrupted validation and test prediction."""

import ast
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


MODEL_FILES = (
    "augmentation.py", "captions.py", "cnn_vision.py", "count_model.py",
    "refine.py", "solve.py", "vision.py",
    "instance_data.py", "instance_splitter.py", "instance_vision.py",
    "hard_views.py", "scene_cnn.py", "resnet_vision.py",
)


def input_signature(data_root, fit_paths, target_paths, phase):
    digest = sha256()
    digest.update(phase.encode())
    files = ("train.csv", "val.csv")
    if phase == "submission":
        files += ("test.csv", "sample_submission.csv")
    for name in files:
        path = data_root / name
        if path.is_file():
            digest.update(name.encode())
            digest.update(path.read_bytes())
    for key, path in sorted({**fit_paths, **target_paths}.items()):
        digest.update(repr(key).encode("utf-8"))
        digest.update(Path(path).read_bytes())
    source_root = Path(__file__).resolve().parent
    for name in MODEL_FILES:
        digest.update(name.encode())
        digest.update((source_root / name).read_bytes())
    program = ast.parse((source_root / "experiment.py").read_text(encoding="utf-8"))
    for node in program.body:
        if isinstance(node, ast.FunctionDef) and node.name in {
            "_encode", "_prepare", "_fit_predict", "_blend", "_replay",
        }:
            digest.update(ast.dump(node, include_attributes=False).encode("utf-8"))
    for library in ("numpy", "scipy", "scikit-learn", "catboost", "Pillow", "torch", "torchvision"):
        digest.update(f"{library}={version(library)}".encode())
    return digest.hexdigest()


def branch_signature(signature, branch, backend, threads):
    content = json.dumps(
        dict(input=signature, branch=branch, backend=backend, threads=threads),
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    )
    return sha256(content.encode()).hexdigest()


def load_checkpoint(path, fingerprint, ids):
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as stored:
            if stored["fingerprint"].item() != fingerprint:
                return None
            if not np.array_equal(stored["ids"], np.asarray(ids, dtype=str)):
                return None
            scores = stored["scores"].copy()
        if scores.shape != (len(ids),) or not np.isfinite(scores).all():
            return None
        return scores
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return None


def save_checkpoint(path, fingerprint, ids, scores):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (len(ids),) or not np.isfinite(scores).all():
        raise ValueError("A complete finite score vector is required for a branch checkpoint")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream, fingerprint=np.asarray(fingerprint),
            ids=np.asarray(ids, dtype=str), scores=scores,
        )
    temporary.replace(path)
