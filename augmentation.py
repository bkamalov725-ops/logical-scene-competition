"""Deterministic, label-preserving views of supplied training scenes."""

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


PROFILES = ("none", "photo", "flip", "mixed")
_HORIZONTAL_WORDS = {
    "left": "right", "right": "left", "leftmost": "rightmost", "rightmost": "leftmost",
}
_HORIZONTAL = re.compile(r"\b(leftmost|rightmost|left|right)\b", re.IGNORECASE)


@dataclass(frozen=True)
class ImageVariant:
    path: Path
    seed: int
    flipped: bool = False
    gain: float = 1.0
    brightness: float = 0.0
    noise: float = 0.0
    blur: float = 0.0


def read_rgb(source):
    path = source.path if isinstance(source, ImageVariant) else source
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    return transform_pixels(rgb, source) if isinstance(source, ImageVariant) else rgb


def transform_pixels(rgb, variant, noise=True):
    result = rgb[:, ::-1].copy() if variant.flipped else rgb.copy()
    if variant.gain != 1.0 or variant.brightness:
        result = (result - 128.0) * variant.gain + 128.0 + variant.brightness
    if variant.blur:
        result = ndi.gaussian_filter(result, sigma=(variant.blur, variant.blur, 0))
    if noise and variant.noise:
        rng = np.random.default_rng(variant.seed)
        result += rng.normal(0, variant.noise, result.shape).astype(np.float32)
    return np.clip(result, 0, 255).astype(np.float32, copy=False)


def reference_background(background, threshold, source):
    if not isinstance(source, ImageVariant):
        return background, threshold
    background = transform_pixels(background, source, noise=False)
    threshold = threshold[:, ::-1] if source.flipped else threshold
    return background, threshold * source.gain


def object_patch(rgb, mask, y_start, x_start, output_size):
    ys, xs = np.nonzero(mask)
    top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    height, width = bottom - top, right - left
    padding = max(2, round(max(height, width) * 0.10))
    top = max(0, y_start + top - padding)
    bottom = min(rgb.shape[0], y_start + bottom + padding)
    left = max(0, x_start + left - padding)
    right = min(rgb.shape[1], x_start + right + padding)
    full_mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    full_mask[y_start:y_start + mask.shape[0], x_start:x_start + mask.shape[1]] = mask * 255
    patch = rgb[top:bottom, left:right]
    support = full_mask[top:bottom, left:right]
    return _resize_object_view(patch, support, output_size)


def _resize_object_view(patch, support, output_size):
    scale = (output_size - 4) / max(patch.shape[:2])
    width, height = max(1, round(patch.shape[1] * scale)), max(1, round(patch.shape[0] * scale))
    resized = np.asarray(Image.fromarray(patch.astype(np.uint8)).resize(
        (width, height), Image.Resampling.BILINEAR,
    ))
    mask_resized = np.asarray(Image.fromarray(support).resize(
        (width, height), Image.Resampling.NEAREST,
    ))
    output = np.zeros((4, output_size, output_size), dtype=np.uint8)
    output[:3] = 128
    y_offset, x_offset = (output_size - height) // 2, (output_size - width) // 2
    output[:3, y_offset:y_offset + height, x_offset:x_offset + width] = resized.transpose(2, 0, 1)
    output[3, y_offset:y_offset + height, x_offset:x_offset + width] = mask_resized
    return output


def contact_patches(rgb, proposals, output_size, clear_support=True):
    """Find visible contact borders and cache target-masked training crops."""
    for index, target in enumerate(proposals):
        if target.support is None:
            continue
        left, top, right, bottom = target.bounds
        x0, y0 = max(0, left - 3), max(0, top - 3)
        x1, y1 = min(rgb.shape[1], right + 3), min(rgb.shape[0], bottom + 3)
        support = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        support[top - y0:bottom - y0, left - x0:right - x0] = target.support
        border = ndi.binary_dilation(support, iterations=2) & ~support
        best = None
        for neighbor_index, neighbor in enumerate(proposals):
            if index == neighbor_index or neighbor.support is None:
                continue
            if neighbor.support.sum() < max(20, target.support.sum() * 0.15):
                continue
            nl, nt, nr, nb = neighbor.bounds
            ix0, iy0, ix1, iy1 = max(x0, nl), max(y0, nt), min(x1, nr), min(y1, nb)
            if ix0 >= ix1 or iy0 >= iy1:
                continue
            touching = border[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] & (
                neighbor.support[iy0 - nt:iy1 - nt, ix0 - nl:ix1 - nl] > 0
            )
            if touching.sum() >= 2 and (best is None or touching.sum() > best[0]):
                ys, xs = np.nonzero(touching)
                best = (int(touching.sum()), ix0 + float(np.median(xs)), iy0 + float(np.median(ys)))
        if best is None:
            continue
        _, center_x, center_y = best
        side = max(12, round(max(right - left, bottom - top) * 0.85))
        crop_left, crop_top = max(0, round(center_x - side / 2)), max(0, round(center_y - side / 2))
        crop_right, crop_bottom = min(rgb.shape[1], crop_left + side), min(rgb.shape[0], crop_top + side)
        local_mask = np.zeros((crop_bottom - crop_top, crop_right - crop_left), dtype=np.uint8)
        ix0, iy0 = max(crop_left, left), max(crop_top, top)
        ix1, iy1 = min(crop_right, right), min(crop_bottom, bottom)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        local_mask[iy0 - crop_top:iy1 - crop_top, ix0 - crop_left:ix1 - crop_left] = (
            target.support[iy0 - top:iy1 - top, ix0 - left:ix1 - left] * 255
        )
        if (local_mask > 0).sum() >= max(8, target.support.sum() * 0.15):
            target.contact_patch = _resize_object_view(
                rgb[crop_top:crop_bottom, crop_left:crop_right], local_mask, output_size,
            )
    if clear_support:
        for proposal in proposals:
            proposal.support = None


def reflect_caption(caption):
    return _HORIZONTAL.sub(lambda match: _HORIZONTAL_WORDS[match[0].lower()], caption)


def partial_object_masks(mask, seed):
    """Crop object pixels while retaining enough support for weak attribute labels."""
    ys, xs = np.nonzero(mask)
    if len(ys) < 45:
        return []
    top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    height, width = bottom - top, right - left
    if min(height, width) < 6:
        return []
    rng = np.random.default_rng(seed)
    masks = []
    for _ in range(2):
        crop_height = max(4, round(height * rng.uniform(0.65, 1.0)))
        crop_width = max(4, round(width * rng.uniform(0.60, 0.95)))
        y_start = rng.integers(top, bottom - crop_height + 1)
        x_start = rng.integers(left, right - crop_width + 1)
        partial = np.zeros_like(mask)
        partial[y_start:y_start + crop_height, x_start:x_start + crop_width] = (
            mask[y_start:y_start + crop_height, x_start:x_start + crop_width]
        )
        retained = partial.sum() / len(ys)
        if partial.sum() >= 18 and 0.35 <= retained <= 0.85:
            masks.append(partial)
    return masks


def _variant(path, scene, name, seed):
    digest = sha256(f"{seed}|{scene!r}|{name}".encode("utf-8")).digest()
    scene_seed = int.from_bytes(digest[:8], "little")
    if name == "flip":
        return ImageVariant(Path(path), scene_seed, flipped=True)
    rng = np.random.default_rng(scene_seed)
    return ImageVariant(
        Path(path), scene_seed,
        gain=float(rng.uniform(0.97, 1.03)),
        brightness=float(rng.uniform(-3, 3)),
        noise=float(rng.uniform(0.25, 0.80)),
        blur=float(rng.choice((0.0, 0.25, 0.35))),
    )


def augment_training(rows, paths, profile="none", seed=42):
    if profile not in PROFILES:
        raise ValueError(f"Unknown augmentation profile {profile!r}")
    if profile == "none":
        return rows, paths
    if any("label" not in row for row in rows):
        raise ValueError("Training augmentation requires labeled rows")
    if any(isinstance(path, ImageVariant) for path in paths.values()):
        raise ValueError("Pass original scenes to augment_training")
    views = ("photo", "flip") if profile == "mixed" else (profile,)
    expanded_rows, expanded_paths = list(rows), dict(paths)
    for name in views:
        variants = {scene: (*scene, f"augment_{name}") for scene in paths}
        for scene, source in paths.items():
            expanded_paths[variants[scene]] = _variant(source, scene, name, seed)
        for row in rows:
            query = row["query"]
            caption = row["caption"]
            if name == "flip":
                caption = reflect_caption(caption)
                if query is not None:
                    relation = {"left": "right", "right": "left"}.get(query.relation, query.relation)
                    query = replace(query, relation=relation)
            copied = {
                **row, "scene": variants[row["scene"]], "caption": caption, "query": query,
                "source_scene": row.get("source_scene", row["scene"]),
                "id": f"{row['id']}@augment_{name}",
            }
            if row.get("pair_id"):
                copied["pair_id"] = f"{row['pair_id']}@augment_{name}"
            expanded_rows.append(copied)
    print(f"Training augmentation {profile}: {len(paths)} -> {len(expanded_paths)} views, "
          f"{len(rows)} -> {len(expanded_rows)} captions", flush=True)
    return expanded_rows, expanded_paths
