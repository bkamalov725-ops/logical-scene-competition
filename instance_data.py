"""Train-only pseudo objects and reproducible synthetic instance overlaps."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from augmentation import ImageVariant, read_rgb
from vision import COLORS


@dataclass
class Donor:
    rgb: np.ndarray
    mask: np.ndarray
    color: int
    scene: str
    shape: str
    count_anchored: bool


def harvest_donors(proposals, paths, supervision, shape_model=None, seed=42, maximum=4096):
    """Keep isolated, single-basin masks; these are pseudo masks, not manual labels."""
    by_color = defaultdict(list)
    for scene, items in proposals.items():
        if isinstance(paths[scene], ImageVariant) or not items:
            continue
        anchored = {}
        for query, label in supervision.get(scene, ()):
            if (label and query is not None and query.category == "counting"
                    and query.subject.color and not query.subject.shape
                    and not query.subject.size and not query.subject.material):
                anchored[query.subject.color] = query.number
        names = [max(item.detection.color, key=item.detection.color.get) for item in items]
        predictions = shape_model.predict_proba(np.stack([item.features for item in items])) if shape_model else None
        image = None
        for index, item in enumerate(items):
            mask = item.support
            if mask is None:
                continue
            height, width = mask.shape
            area = int(mask.sum())
            if (area < 70 or min(height, width) < 7 or max(height, width) / min(height, width) > 2.7
                    or area / (height * width) < 0.50 or item.detection.confidence < 0.75):
                continue
            color = names[index]
            anchor = anchored.get(color) == 1 and names.count(color) == 1
            if anchored.get(color) == 0:
                continue
            distance = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
            peaks, number = ndi.label((distance == ndi.maximum_filter(distance, size=5)) & (distance > distance.max() * 0.65))
            if not anchor and number > 1:
                continue
            left, top, right, bottom = item.bounds
            isolated = True
            for other_index, other in enumerate(items):
                if index == other_index:
                    continue
                ol, ot, ore, ob = other.bounds
                intersection = max(0, min(right, ore) - max(left, ol)) * max(0, min(bottom, ob) - max(top, ot))
                if intersection > 0.10 * width * height:
                    isolated = False
                    break
                if color == names[other_index]:
                    gap_x = max(left - ore, ol - right, 0)
                    gap_y = max(top - ob, ot - bottom, 0)
                    if max(gap_x, gap_y) <= 2:
                        isolated = False
                        break
            if not isolated:
                continue
            shape = "unknown"
            if predictions is not None:
                probability = predictions[index]
                if not anchor and probability.max() < 0.66:
                    continue
                shape = str(shape_model.classes_[probability.argmax()])
            if image is None:
                image = read_rgb(paths[scene]).astype(np.uint8)
            by_color[COLORS.index(color)].append(Donor(
                image[top:bottom, left:right].copy(), mask.astype(bool).copy(),
                COLORS.index(color), repr(scene), shape, bool(anchor),
            ))
    rng = np.random.default_rng(seed)
    selected = []
    for color in sorted(by_color):
        candidates = by_color[color]
        limit = min(len(candidates), max(1, maximum // len(by_color)))
        selected.extend(candidates[index] for index in rng.permutation(len(candidates))[:limit])
    if len(selected) < 24 or len({item.scene for item in selected}) < 4:
        raise ValueError(f"Too few reliable training pseudo objects: {len(selected)}. Need at least 24 from four scenes.")
    return selected


def pack_region(rgb, mask, side, labels=None):
    ys, xs = np.nonzero(mask)
    if not len(ys):
        raise ValueError("An instance crop needs foreground pixels")
    padding = max(3, round(max(np.ptp(ys), np.ptp(xs)) * 0.12))
    top, left = max(0, int(ys.min()) - padding), max(0, int(xs.min()) - padding)
    bottom, right = min(mask.shape[0], int(ys.max()) + padding + 1), min(mask.shape[1], int(xs.max()) + padding + 1)
    height, width = bottom - top, right - left
    scale = (side - 6) / max(height, width)
    rh, rw = max(1, round(height * scale)), max(1, round(width * scale))
    oy, ox = (side - rh) // 2, (side - rw) // 2
    pixels = np.full((4, side, side), 128, dtype=np.uint8)
    pixels[3] = 0
    pixels[:3, oy:oy + rh, ox:ox + rw] = np.asarray(Image.fromarray(rgb[top:bottom, left:right].astype(np.uint8)).resize(
        (rw, rh), Image.Resampling.BILINEAR,
    )).transpose(2, 0, 1)
    pixels[3, oy:oy + rh, ox:ox + rw] = np.asarray(Image.fromarray(mask[top:bottom, left:right].astype(np.uint8) * 255).resize(
        (rw, rh), Image.Resampling.NEAREST,
    ))
    frame = (top, left, height, width, oy, ox, rh, rw)
    resized_labels = None
    if labels is not None:
        resized_labels = np.zeros((side, side), dtype=np.uint8)
        resized_labels[oy:oy + rh, ox:ox + rw] = np.asarray(Image.fromarray(labels[top:bottom, left:right]).resize(
            (rw, rh), Image.Resampling.NEAREST,
        ))
    return pixels, frame, resized_labels


def restore_map(probabilities, frame):
    _, _, height, width, oy, ox, rh, rw = frame
    return np.asarray(Image.fromarray(probabilities[oy:oy + rh, ox:ox + rw].astype(np.float32)).resize(
        (width, height), Image.Resampling.BILINEAR,
    ))


def target_maps(labels):
    """Internal contact boundaries and one interior center per visible instance."""
    boundary = np.zeros(labels.shape, dtype=bool)
    for axis in (0, 1):
        a = [slice(None), slice(None)]
        b = [slice(None), slice(None)]
        a[axis], b[axis] = slice(1, None), slice(None, -1)
        contact = (labels[tuple(a)] > 0) & (labels[tuple(b)] > 0) & (labels[tuple(a)] != labels[tuple(b)])
        boundary[tuple(a)] |= contact
        boundary[tuple(b)] |= contact
    boundary = ndi.binary_dilation(boundary) & (labels > 0)
    heat = np.zeros(labels.shape, dtype=np.float32)
    yy, xx = np.indices(labels.shape)
    for identifier in np.unique(labels[labels > 0]):
        mask = labels == identifier
        distance = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
        y, x = np.unravel_index(distance.argmax(), distance.shape)
        heat = np.maximum(heat, np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 1.7 ** 2)))
    return np.stack((boundary.astype(np.uint8) * 255, np.rint(heat * 255).astype(np.uint8)))


class OverlapComposer:
    def __init__(self, donors, background, side=80):
        self.donors = donors
        self.side = side
        self.background = background.astype(np.uint8)
        self.by_color = defaultdict(list)
        for index, donor in enumerate(donors):
            self.by_color[donor.color].append(index)
        self.pair_colors = [color for color, indices in self.by_color.items() if len(indices) >= 2]

    def make(self, seed):
        rng = np.random.default_rng(seed)
        for _ in range(24):
            count = int(rng.choice((1, 2, 3, 4), p=(0.34, 0.48, 0.15, 0.03)))
            same_color = bool(rng.random() < 0.65 and self.pair_colors)
            if same_color:
                color = int(rng.choice(self.pair_colors))
                indices = rng.choice(self.by_color[color], count, replace=len(self.by_color[color]) < count)
            else:
                indices = rng.choice(len(self.donors), count, replace=len(self.donors) < count)
            side = self.side
            bg = self.background
            y0 = int(rng.integers(0, max(1, bg.shape[0] - side + 1)))
            x0 = int(rng.integers(0, max(1, bg.shape[1] - side + 1)))
            rgb = np.asarray(Image.fromarray(bg[y0:y0 + side, x0:x0 + side]).resize((side, side))).copy()
            labels = np.zeros((side, side), dtype=np.uint8)
            original_areas = []
            offset = float(rng.uniform(0, 2 * np.pi))
            for instance, index in enumerate(indices, 1):
                donor = self.donors[int(index)]
                extent = side * rng.uniform(0.40, 0.66 if count < 3 else 0.54)
                ratio = extent / max(donor.mask.shape)
                height, width = [max(5, round(value * ratio)) for value in donor.mask.shape]
                texture = np.asarray(Image.fromarray(donor.rgb).resize((width, height), Image.Resampling.BILINEAR))
                mask = np.asarray(Image.fromarray(donor.mask.astype(np.uint8)).resize((width, height), Image.Resampling.NEAREST)).astype(bool)
                if rng.random() < 0.5:
                    texture, mask = texture[:, ::-1], mask[:, ::-1]
                angle = offset + 2 * np.pi * (instance - 1) / count
                radius = 0 if count == 1 else side * rng.uniform(0.105, 0.18)
                top = int(np.clip(round(side / 2 + np.sin(angle) * radius - height / 2), 2, side - height - 2))
                left = int(np.clip(round(side / 2 + np.cos(angle) * radius - width / 2), 2, side - width - 2))
                rgb[top:top + height, left:left + width][mask] = texture[mask]
                labels[top:top + height, left:left + width][mask] = instance
                original_areas.append(mask.sum())
            if any((labels == index).sum() < max(14, area * 0.20) for index, area in enumerate(original_areas, 1)):
                continue
            # Sometimes the input mask selects just one color while other-colored
            # foreground remains in RGB, as it does during actual inference.
            if not same_color and count > 1 and rng.random() < 0.35:
                target_color = self.donors[int(indices[0])].color
                for instance, index in enumerate(indices, 1):
                    if self.donors[int(index)].color != target_color:
                        labels[labels == instance] = 0
            visible = np.unique(labels[labels > 0])
            if len(visible) > 1 and ndi.label(labels > 0, np.ones((3, 3)))[1] != 1:
                continue
            pixels, _, resized = pack_region(rgb, labels > 0, side, labels)
            if any((resized == index).sum() < 8 for index in visible):
                continue
            pixels[:3] = np.clip(
                (pixels[:3].astype(float) - 128) * rng.uniform(0.94, 1.06) + 128 + rng.uniform(-3, 3), 0, 255,
            ).astype(np.uint8)
            return pixels, target_maps(resized), len(visible) - 1, int(same_color and len(visible) > 1)
        # Every item is deterministic, including a rare fallback to a single donor.
        donor = self.donors[int(rng.integers(len(self.donors)))]
        labels = donor.mask.astype(np.uint8)
        pixels, _, labels = pack_region(donor.rgb, donor.mask, self.side, labels)
        return pixels, target_maps(labels), 0, 0

    def dataset(self, count, seed, workers=4):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            items = list(pool.map(self.make, (seed + index * 15485863 for index in range(count))))
        pixels, targets, counts, same = zip(*items)
        return np.stack(pixels), np.stack(targets), np.asarray(counts, dtype=np.int64), {
            "samples": count, "same_color_multiple": int(sum(same)),
            "count_histogram": np.bincount(counts, minlength=4).tolist(),
        }
