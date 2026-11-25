"""Portable numeric-only storage of permitted torchvision ImageNet weights."""

import hashlib
from io import BytesIO
import json

import numpy as np
import torch


URL = "https://download.pytorch.org/models/resnet50-11ad3fa6.pth"
SOURCE_SHA256 = "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca"


def pack_codes(values, bits):
    values = np.asarray(values, dtype=np.uint8).reshape(-1)
    binary = (values[:, None] >> np.arange(bits, dtype=np.uint8)) & 1
    return np.packbits(binary.reshape(-1), bitorder="little")


def unpack_codes(packed, count, bits):
    binary = np.unpackbits(packed, bitorder="little", count=count * bits)
    return (binary.reshape(count, bits).astype(np.uint8) * (1 << np.arange(bits))).sum(1)


def pack_state(state, bits=5):
    """Quantize per output channel for distribution; compute remains float/AMP."""
    entries, arrays = [], {}
    maximum = 2 ** (bits - 1) - 1
    for index, (name, tensor) in enumerate(state.items()):
        if name.startswith("fc."):
            continue
        value = tensor.detach().cpu().numpy()
        key = f"a{index}"
        entry = dict(name=name, key=key, shape=list(value.shape))
        if value.ndim == 4:
            scale = np.maximum(np.abs(value).reshape(value.shape[0], -1).max(1) / maximum, 1e-10)
            scale = scale.astype(np.float32)
            quantized = np.clip(np.rint(value / scale.astype(np.float32)[:, None, None, None]),
                                -maximum, maximum).astype(np.int16) + maximum
            arrays[key] = pack_codes(quantized, bits)
            arrays[key + "s"] = scale
            entry.update(kind="quantized", bits=bits, maximum=maximum)
        else:
            arrays[key] = value.astype(np.float32 if value.dtype.kind == "f" else np.int64)
            entry["kind"] = "array"
        entries.append(entry)
    metadata = dict(source=URL, source_sha256=SOURCE_SHA256, architecture="resnet50",
                    weights="IMAGENET1K_V2", storage_bits=bits, entries=entries,
                    note="ImageNet classification weights only; no competition fitting")
    arrays["metadata"] = np.asarray(json.dumps(metadata))
    stream = BytesIO()
    np.savez_compressed(stream, **arrays)
    return stream.getvalue(), metadata


def read_state(path):
    state = {}
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
        if metadata["source_sha256"] != SOURCE_SHA256:
            raise ValueError("Unexpected pretrained weight provenance")
        for entry in metadata["entries"]:
            key, shape = entry["key"], entry["shape"]
            if entry["kind"] == "quantized":
                value = unpack_codes(archive[key], int(np.prod(shape)), entry["bits"])
                value = value.reshape(shape).astype(np.float32) - entry["maximum"]
                value *= archive[key + "s"].astype(np.float32)[:, None, None, None]
            else:
                value = archive[key].copy()
            state[entry["name"]] = torch.from_numpy(value)
    return state, metadata


def build_archive(source, output, bits=5):
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest() != SOURCE_SHA256:
        raise ValueError("Official ImageNet weight SHA-256 mismatch")
    payload, metadata = pack_state(torch.load(source, map_location="cpu", weights_only=True), bits)
    output.write_bytes(payload)
    return dict(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest(),
                storage_bits=metadata["storage_bits"], source_sha256=SOURCE_SHA256)
