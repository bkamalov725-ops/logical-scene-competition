from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier
from augmentation import ImageVariant, contact_patches, object_patch, partial_object_masks, read_rgb, reference_background


COLORS = ("gray", "red", "brown", "yellow", "green", "cyan", "blue", "purple")
SHAPES = ("cube", "sphere", "cylinder")
MATERIALS = ("rubber", "metal")
SIZES = ("small", "large")
ATTRIBUTE_VALUES = {"color": COLORS, "shape": SHAPES, "material": MATERIALS, "size": SIZES}
HUE_CENTERS = np.array([0.0, 0.073, 0.155, 0.31, 0.50, 0.628, 0.766])


@dataclass
class DetectedObject:
    x: float
    y: float
    depth: float
    width: float
    height: float
    confidence: float
    color: dict[str, float]
    shape: dict[str, float]
    material: dict[str, float]
    size: dict[str, float]


@dataclass
class _Proposal:
    detection: DetectedObject
    features: np.ndarray
    bounds: tuple[int, int, int, int]
    partial_features: tuple = ()
    patch: np.ndarray | None = None
    support: np.ndarray | None = None
    contact_patch: np.ndarray | None = None


@dataclass(frozen=True)
class _ProposalView:
    color_area: int
    gray_area: int
    gray_dark: int
    gray_light: int
    color_residual: int
    split_saddle: float
    split_radius: float
    gray_edges: bool = False
    peak_min_radius: float = 2.8


PROPOSAL_VIEWS = {
    "base": _ProposalView(16, 21, 28, 31, 9, 0.74, 0.41),
    "recall": _ProposalView(12, 16, 23, 27, 8, 0.80, 0.37),
    "texture": _ProposalView(22, 21, 31, 35, 11, 0.69, 0.46, gray_edges=True),
    "occlusion": _ProposalView(9, 12, 20, 24, 7, 0.88, 0.23,
                              gray_edges=True, peak_min_radius=1.8),
}


def _read_rgb(path: str | Path) -> np.ndarray:
    return read_rgb(path)


def _hue(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    red, green, blue = np.moveaxis(rgb, -1, 0)
    high = np.maximum(np.maximum(red, green), blue)
    low = np.minimum(np.minimum(red, green), blue)
    chroma = high - low
    scale = np.maximum(chroma, 1)
    hue = np.where(
        high == red,
        (green - blue) / scale,
        np.where(high == green, 2 + (blue - red) / scale, 4 + (red - green) / scale),
    )
    return (hue / 6) % 1, chroma, high


def _pixel_colors(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hue, chroma, value = _hue(rgb)
    distance = np.abs(hue[..., None] - HUE_CENTERS)
    colors = 1 + np.minimum(distance, 1 - distance).argmin(axis=-1)
    colors[(chroma < 13) | (chroma < 0.13 * value)] = 0
    return colors, chroma, value


def _distribution(names: Sequence[str], values: np.ndarray) -> dict[str, float]:
    probabilities = values / values.sum()
    return dict(zip(names, probabilities.tolist()))


def _silhouette_features(crop: np.ndarray, local_brightness: np.ndarray) -> np.ndarray:
    height, width = crop.shape
    columns = np.rint(np.linspace(0.12, 0.88, 6) * (width - 1)).astype(int)
    rows = np.rint(np.linspace(0.12, 0.88, 6) * (height - 1)).astype(int)
    profile = crop[:, columns]
    top = profile.argmax(axis=0) / height
    bottom = profile[::-1].argmax(axis=0) / height
    horizontal = crop[rows, :]
    left = horizontal.argmax(axis=1) / width
    right = horizontal[:, ::-1].argmax(axis=1) / width
    ys, xs = np.nonzero(crop)
    values = local_brightness[ys, xs]
    value_limit = max(float(np.median(values)), 26)
    cells = 3 * (3 * ys // height) + (3 * xs // width)
    counts = np.bincount(cells, minlength=9)
    means = np.bincount(cells, weights=values, minlength=9) / np.maximum(counts, 1)
    maxima = np.zeros(9, dtype=float)
    np.maximum.at(maxima, cells, values)
    interior = (maxima - means) / value_limit
    vertical_edge = np.abs(np.diff(local_brightness, axis=0))[crop[1:] & crop[:-1]]
    horizontal_edge = np.abs(np.diff(local_brightness, axis=1))[crop[:, 1:] & crop[:, :-1]]
    edges = np.concatenate((vertical_edge, horizontal_edge))
    edge_quantiles = np.percentile(edges, [50, 85, 95]) / value_limit if len(edges) else np.zeros(3)
    return np.concatenate((top, bottom, left, right, profile.mean(axis=0),
                           horizontal.mean(axis=1), interior, edge_quantiles))


def _split_region(mask: np.ndarray, view: _ProposalView) -> list[np.ndarray]:
    if mask.sum() < 55:
        return [mask]
    distances = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    radius = distances.max()
    if radius < 3.4:
        return [mask]
    peaks = ((distances == ndi.maximum_filter(distances, size=5))
             & (distances >= max(view.peak_min_radius, view.split_radius * radius)))
    peak_labels, n_peaks = ndi.label(peaks)
    if n_peaks <= 1:
        return [mask]
    centers = np.asarray(ndi.maximum_position(distances, peak_labels, range(1, n_peaks + 1)))
    values = distances[tuple(centers.T)]
    selected = []
    for candidate in centers[np.argsort(-values)]:
        candidate_radius = distances[tuple(candidate)]
        for previous in selected:
            previous_radius = distances[tuple(previous)]
            separation = np.linalg.norm(candidate - previous)
            if separation < 0.68 * (candidate_radius + previous_radius):
                break
            segment = np.linspace(candidate, previous, int(np.ceil(separation)) + 2)
            saddle = distances[tuple(np.rint(segment).astype(int).T)].min()
            if saddle > view.split_saddle * min(candidate_radius, previous_radius):
                break
        else:
            selected.append(candidate)
        if len(selected) == 5:
            break
    if len(selected) < 2:
        return [mask]
    ys, xs = np.nonzero(mask)
    points = np.column_stack((ys, xs))
    sites = np.asarray(selected)
    separation = np.square(points[:, None, :] - sites).sum(axis=-1).argmin(axis=1)
    regions = []
    for index in range(len(sites)):
        member = separation == index
        region = np.zeros_like(mask)
        region[ys[member], xs[member]] = True
        if member.sum() >= 12:
            regions.append(region)
    return regions if len(regions) >= 2 else [mask]


def _proposal(
    mask: np.ndarray,
    y_start: int,
    x_start: int,
    image_shape: tuple[int, int],
    rgb: np.ndarray,
    pixel_colors: np.ndarray,
    residual: np.ndarray,
    background: np.ndarray,
    color_index: int,
    min_area: int,
    edge_strength: np.ndarray | None,
    allow_fragments: bool = False,
) -> _Proposal | None:
    ys, xs = np.nonzero(mask)
    area = len(ys)
    if area < min_area:
        return None
    top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    width, height = right - left, bottom - top
    fill = area / (width * height)
    if (min(width, height) < (2 if allow_fragments else 3)
            or fill < (0.12 if allow_fragments else 0.21)
            or max(width, height) / min(width, height) > (8.0 if allow_fragments else 4.4)):
        return None
    image_height, image_width = image_shape
    x = float((x_start + xs.mean() + 0.5) / image_width)
    y = float((y_start + ys.mean() + 0.5) / image_height)
    depth = float((y_start + bottom) / image_height)
    crop = mask[top:bottom, left:right]
    eroded = ndi.binary_erosion(crop)
    perimeter = area - eroded.sum()
    row_fill = crop.mean(axis=1)
    col_fill = crop.mean(axis=0)
    edge_rows = max(1, round(height * 0.22))
    edge_cols = max(1, round(width * 0.22))
    top_fill = row_fill[:edge_rows].mean()
    bottom_fill = row_fill[-edge_rows:].mean()
    left_fill = col_fill[:edge_cols].mean()
    right_fill = col_fill[-edge_cols:].mean()
    roundness = 4 * np.pi * area / max(perimeter * perimeter, 1)
    details = rgb[mask]
    value = details.max(axis=1)
    brightness = details.mean(axis=1)
    chroma = value - details.min(axis=1)
    value_quantiles = np.percentile(value, [5, 15, 35, 50, 65, 85, 95, 99])
    gray_background = background[mask].mean(axis=1)
    brightness_delta = brightness - gray_background
    contrast = np.percentile(residual[mask], [15, 50, 85, 98])
    boundaries = crop & ~eroded
    local_brightness = rgb[top:bottom, left:right].mean(axis=-1)
    crop_symmetric = (crop == crop[:, ::-1]).mean()
    corner_fill = min(top_fill, bottom_fill)
    relative_scale = float(np.sqrt(area) / (0.55 + 0.85 * depth))
    edge_brightness = local_brightness[boundaries].mean()
    inner_brightness = local_brightness[eroded].mean() if eroded.any() else brightness.mean()

    color_counts = np.bincount(pixel_colors[mask], minlength=len(COLORS)).astype(float)
    color_probabilities = np.full(len(COLORS), 0.0025)
    color_probabilities[color_index] += 0.96
    color_probabilities += 0.02 * (color_counts / color_counts.sum())

    cube_score = np.clip(0.85 + 3.8 * (fill - 0.73) + 0.85 * abs(top_fill - bottom_fill), 0.25, 1.8)
    sphere_score = np.clip(1.0 - 2 * (fill - 0.74) - 1.15 * abs(top_fill - bottom_fill), 0.23, 1.8)
    cylinder_score = np.clip(0.78 + 1.55 * (min(width, height) / max(width, height) - 0.70), 0.4, 1.2)
    size_large = float(np.clip((relative_scale - 9.0) / 17.0, 0.08, 0.92))
    spectral_highlight = (value_quantiles[-1] - value_quantiles[4]) / max(45, value_quantiles[4])
    material_metal = float(np.clip(0.23 + 0.7 * spectral_highlight, 0.1, 0.85))
    confidence = 0.984 - 0.47 * np.exp(-area / 24) - 0.16 * np.exp(-contrast[1] / 16)
    if color_index == 0:
        confidence -= 0.32 * np.clip((48 - contrast[1]) / 20, 0, 1)
        if edge_strength is not None:
            strong_edge = np.percentile(edge_strength[mask], 90)
            confidence *= 0.45 + 0.55 * np.clip((strong_edge - 2) / 7, 0, 1)
    confidence = float(np.clip(confidence, 0.1, 0.99))

    shape = _distribution(SHAPES, np.array([cube_score, sphere_score, cylinder_score]))
    features = np.concatenate(
        [
            [area, width, height, width / height, fill, perimeter, roundness, relative_scale, x, y, depth],
            [top_fill, bottom_fill, left_fill, right_fill, crop_symmetric, corner_fill],
            [row_fill.std(), col_fill.std(), edge_brightness, inner_brightness, inner_brightness - edge_brightness],
            [brightness.mean(), brightness.std(), chroma.mean(), chroma.std(), spectral_highlight],
            [brightness_delta.mean(), brightness_delta.std(), (value > 245).mean(), (chroma < 12).mean()],
            details.mean(axis=0),
            details.std(axis=0),
            value_quantiles,
            contrast,
            color_counts / color_counts.sum(),
            _silhouette_features(crop, local_brightness),
        ]
    ).astype(np.float32)
    return _Proposal(
        DetectedObject(
            x=x,
            y=y,
            depth=depth,
            width=float(width / image_width),
            height=float(height / image_height),
            confidence=confidence,
            color=_distribution(COLORS, color_probabilities),
            shape=shape,
            material={"rubber": 1 - material_metal, "metal": material_metal},
            size={"small": 1 - size_large, "large": size_large},
        ),
        features,
        (x_start + left, y_start + top, x_start + right, y_start + bottom),
    )


def _add_context(proposals: list[_Proposal]) -> None:
    if not proposals:
        return
    bounds = np.array([item.bounds for item in proposals], dtype=float)
    sizes = (bounds[:, 2] - bounds[:, 0]) * (bounds[:, 3] - bounds[:, 1])
    area = np.array([item.features[0] for item in proposals])
    colors = np.array([max(item.detection.color, key=item.detection.color.get) for item in proposals])
    intersections = np.maximum(
        np.minimum(bounds[:, None, 2:], bounds[None, :, 2:])
        - np.maximum(bounds[:, None, :2], bounds[None, :, :2]), 0,
    ).prod(axis=-1)
    fraction = intersections / sizes[:, None]
    bigger = area[:, None] * 1.45 < area[None, :]
    dominant = bigger & (colors[:, None] != colors[None, :])
    containment = (fraction * dominant).max(axis=1)
    gaps = np.maximum(
        np.maximum(bounds[:, None, :2] - bounds[None, :, 2:],
                   bounds[None, :, :2] - bounds[:, None, 2:]), 0,
    )
    distance_to_larger = np.min(np.where(dominant, np.linalg.norm(gaps, axis=-1), 50), axis=1)
    for item, overlap, nearby in zip(proposals, containment, distance_to_larger):
        item.features = np.r_[item.features, overlap, nearby].astype(np.float32)
        item.partial_features = tuple(
            np.r_[features, overlap, nearby].astype(np.float32)
            for features in item.partial_features
        )
        item.detection.confidence *= 1 - 0.86 * np.clip((overlap - 0.30) / 0.70, 0, 1)


class SceneVision:
    def __init__(self, seed: int = 42, workers: int = 3, max_regions: int = 18,
                 variant: str = "base", partial_objects: bool = False, patch_size: int = 0,
                 contact_training: bool = False, retain_support: bool = False) -> None:
        if variant not in PROPOSAL_VIEWS:
            raise ValueError(f"Unknown scene vision variant: {variant}")
        self.seed = seed
        self.workers = workers
        self.max_regions = max_regions
        self.variant = variant
        self.partial_objects = partial_objects
        self.patch_size = patch_size
        self.contact_training = contact_training
        self.retain_support = retain_support
        self.background: np.ndarray | None = None
        self.background_threshold: np.ndarray | None = None
        self.models: dict[str, ExtraTreesClassifier] = {}
        self.training_paths: dict[str, str | Path] = {}
        self.training_proposals: dict[str, list[_Proposal]] = {}
        self.supervision_counts: dict[str, int] = {}
        self.existence_model: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def _fit_background(self, image_paths: Mapping[str, str | Path]) -> None:
        rng = np.random.default_rng(self.seed)
        paths = [path for path in image_paths.values() if not isinstance(path, ImageVariant)]
        sample = rng.choice(len(paths), min(192, len(paths)), replace=False)
        rendered = np.stack([_read_rgb(paths[i]) for i in sample])
        self.background = np.median(rendered, axis=0)
        differences = np.max(np.abs(rendered - self.background), axis=-1)
        self.background_threshold = np.clip(10 + 2.2 * np.median(differences, axis=0), 12, 24)

    def _extract(self, path: str | Path, training: bool = False) -> list[_Proposal]:
        if self.background is None or self.background_threshold is None:
            raise RuntimeError("Call SceneVision.fit before extracting objects.")
        rgb = _read_rgb(path)
        if rgb.shape != self.background.shape:
            raise ValueError(f"Unexpected image dimensions for {path}: {rgb.shape}")
        background, threshold = reference_background(self.background, self.background_threshold, path)
        residual = np.abs(rgb - background).max(axis=-1)
        colors, chroma, value = _pixel_colors(rgb)
        foreground = residual > threshold
        luma = rgb.mean(axis=-1)
        luma_delta = luma - background.mean(axis=-1)
        view = PROPOSAL_VIEWS[self.variant]
        edges = ndi.gaussian_gradient_magnitude(luma, sigma=0.8) if view.gray_edges else None
        make_contacts = training and self.contact_training and not isinstance(path, ImageVariant)
        color_proposals = []
        for color_index in range(len(COLORS)):
            mask = foreground & (colors == color_index)
            if color_index == 0:
                mask &= (luma_delta < -view.gray_dark) | (luma_delta > view.gray_light)
                mask &= ~ndi.binary_dilation((colors != 0) & foreground, iterations=1)
            else:
                mask |= (colors == color_index) & (chroma > 30) & (value > 28) & (residual > view.color_residual)
            mask |= ndi.binary_closing(mask)
            labels, _ = ndi.label(mask, structure=np.ones((3, 3)))
            for region_id, bounds in enumerate(ndi.find_objects(labels), start=1):
                region = labels[bounds] == region_id
                min_area = view.color_area if color_index else view.gray_area
                if region.sum() < min_area:
                    continue
                filled = ndi.binary_fill_holes(region)
                contained = colors[bounds]
                region |= filled & ((contained == 0) | (contained == color_index))
                for subregion in self._split_component(region, view):
                    parameters = dict(
                        y_start=bounds[0].start, x_start=bounds[1].start,
                        image_shape=rgb.shape[:2], rgb=rgb[bounds],
                        pixel_colors=colors[bounds], residual=residual[bounds],
                        background=background[bounds], color_index=color_index,
                        min_area=min(15, min_area),
                        edge_strength=edges[bounds] if edges is not None and color_index == 0 else None,
                    )
                    proposal = _proposal(subregion, **parameters)
                    if proposal is not None:
                        if self.patch_size:
                            proposal.patch = object_patch(
                                rgb, subregion, bounds[0].start, bounds[1].start, self.patch_size,
                            )
                        if make_contacts or self.retain_support:
                            left, top, right, bottom = proposal.bounds
                            proposal.support = subregion[
                                top - bounds[0].start:bottom - bounds[0].start,
                                left - bounds[1].start:right - bounds[1].start,
                            ].astype(np.uint8)
                        if training and self.partial_objects and not isinstance(path, ImageVariant):
                            seed = self.seed + region_id * 997 + bounds[0].start * 733 + bounds[1].start * 1447
                            partials = [
                                _proposal(partial, **parameters)
                                for partial in partial_object_masks(subregion, seed)
                            ]
                            proposal.partial_features = tuple(
                                partial.features for partial in partials if partial is not None
                            )
                        color_proposals.append(proposal)
        _add_context(color_proposals)
        color_proposals.sort(key=lambda p: p.detection.confidence, reverse=True)
        color_proposals = color_proposals[: self.max_regions]
        if make_contacts:
            contact_patches(rgb, color_proposals, self.patch_size, clear_support=not self.retain_support)
        return color_proposals

    def _split_component(self, mask, view):
        return _split_region(mask, view)

    def _extract_all(self, image_paths: Mapping[str, str | Path], training=False) -> dict[str, list[_Proposal]]:
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return dict(zip(image_paths, pool.map(
                self._extract, image_paths.values(), (training for _ in image_paths),
            )))

    def fit(self, image_paths: Mapping[str, str | Path], captions_by_image: Mapping | None = None) -> SceneVision:
        if not image_paths:
            raise ValueError("Training images are required.")
        self.models.clear()
        self.training_paths.clear()
        self.training_proposals.clear()
        self.supervision_counts.clear()
        self.existence_model = None
        self._fit_background(image_paths)
        if captions_by_image:
            self.training_paths = dict(image_paths)
            self.training_proposals = self._extract_all(image_paths, training=True)
            self._fit_existence(captions_by_image)
            self._fit_attributes(captions_by_image)
        return self

    def _fit_existence(self, captions_by_image: Mapping) -> None:
        # Correct missed vs excess detections using exact scene and color counts.
        training = []
        for key, proposals in self.training_proposals.items():
            for caption, label in captions_by_image.get(key, ()):
                if not label or not caption or caption.category != "counting" or caption.number is None:
                    continue
                descriptor = caption.subject
                if descriptor.shape or descriptor.size or descriptor.material:
                    continue
                items = [
                    item for item in proposals
                    if not descriptor.color or item.detection.color.get(descriptor.color, 0) > 0.75
                ]
                if not items:
                    continue
                training.append((items, caption.number))
        self.supervision_counts["existence"] = len(training)
        if len(training) < 40:
            return
        items = [item for group, _ in training for item in group]
        raw = np.stack([item.features for item in items]).astype(float)
        mean = raw.mean(axis=0)
        scale = np.maximum(raw.std(axis=0), 1e-3)
        features = np.column_stack((np.ones(len(raw)), np.clip((raw - mean) / scale, -5, 5)))
        prior = logit(np.clip([item.detection.confidence for item in items], 0.02, 0.98))
        group = np.repeat(np.arange(len(training)), [len(items) for items, _ in training])
        targets = np.array([target for _, target in training])

        def loss(weights):
            probabilities = expit(prior + features @ weights)
            residual = np.bincount(group, weights=probabilities) - targets
            smooth_abs = np.sqrt(residual ** 2 + 0.3)
            uncertainty = probabilities * (1 - probabilities)
            loss_value = smooth_abs.mean() + 0.08 * uncertainty.mean() + 0.013 * (weights @ weights)
            probability_gradient = (residual / smooth_abs)[group] / len(training)
            probability_gradient += 0.08 * (1 - 2 * probabilities) / len(probabilities)
            gradient = features.T @ (probability_gradient * uncertainty) + 0.026 * weights
            return loss_value, gradient

        result = minimize(loss, np.zeros(features.shape[1]), jac=True, method="L-BFGS-B",
                          options={"maxiter": 90})
        if np.isfinite(result.x).all():
            self.existence_model = (mean, scale, result.x)

    def _confidence(self, items: Sequence[_Proposal]) -> np.ndarray:
        prior = np.array([item.detection.confidence for item in items])
        if self.existence_model is None or not len(prior):
            return prior
        mean, scale, weights = self.existence_model
        features = np.stack([item.features for item in items])
        corrections = np.clip((features - mean) / scale, -5, 5) @ weights[1:] + weights[0]
        return expit(logit(np.clip(prior, 0.02, 0.98)) + corrections)

    def _fit_attributes(self, captions_by_image: Mapping) -> None:
        training = {attribute: [] for attribute in ATTRIBUTE_VALUES}
        confirmed = set()
        for key, proposals in self.training_proposals.items():
            confidence = self._confidence(proposals)
            annotations: dict[tuple[int, str], set[str]] = {}
            for caption, label in captions_by_image.get(key, ()):
                if caption is None:
                    continue
                category = caption.category
                if category in {"spatial_counting", "spatial_negation"}:
                    descriptors = [caption.reference] if label else []
                elif category == "negation":
                    descriptors = [caption.subject] if bool(label) != caption.negated else []
                elif category in {"attribute", "binding", "spatial", "counting", "position"} and label:
                    descriptors = [caption.subject]
                    if category in {"binding", "spatial"}:
                        descriptors.append(caption.reference)
                else:
                    continue
                for descriptor in descriptors:
                    if descriptor is None or descriptor.color is None:
                        continue
                    candidates = [
                        i for i, region in enumerate(proposals)
                        if region.detection.color.get(descriptor.color, 0) > 0.75
                        and confidence[i] > 0.70
                    ]
                    expected = caption.number if category == "counting" else 1
                    if len(candidates) != expected or not candidates:
                        continue
                    for index in candidates:
                        for attribute in ATTRIBUTE_VALUES:
                            value = getattr(descriptor, attribute)
                            if value is not None:
                                annotations.setdefault((index, attribute), set()).add(value)
            for (index, attribute), alternatives in annotations.items():
                if len(alternatives) == 1:
                    value = next(iter(alternatives))
                    if value in ATTRIBUTE_VALUES[attribute]:
                        self._attribute_samples(training, attribute, proposals[index], value, 1.0)
                        confirmed.add((key, index, attribute))
        self.supervision_counts["color"] = len(training["color"])
        self._fit_classifier("shape", training["shape"])
        if "shape" in self.models:
            self._expand_binary_attributes(training, confirmed, captions_by_image)
        for attribute in ("size", "material"):
            self._fit_classifier(attribute, training[attribute])

    def _fit_classifier(self, attribute: str, rows: Sequence) -> None:
        self.supervision_counts[attribute] = len(rows)
        if len(rows) < 35 or len({value for _, value, _ in rows}) < 2:
            return
        features, labels, weights = zip(*rows)
        model = ExtraTreesClassifier(
            n_estimators=96,
            min_samples_leaf=3,
            max_features=0.78,
            class_weight="balanced",
            n_jobs=self.workers,
            random_state=self.seed,
        )
        model.fit(np.asarray(features), labels, sample_weight=np.asarray(weights))
        self.models[attribute] = model

    @staticmethod
    def _attribute_samples(training, attribute, proposal, value, weight):
        training[attribute].append((proposal.features, value, weight))
        if attribute in {"shape", "material"}:
            training[attribute].extend(
                (features, value, weight * 0.30) for features in proposal.partial_features
            )

    def _expand_binary_attributes(self, training: dict, confirmed: set, captions_by_image: Mapping) -> None:
        shape_model = self.models["shape"]
        classes = {value: index for index, value in enumerate(shape_model.classes_)}
        flattened = [item for group in self.training_proposals.values() for item in group]
        shape_scores = shape_model.predict_proba(np.stack([item.features for item in flattened]))
        probabilities = self._confidence(flattened)
        start = 0
        for key, proposals in self.training_proposals.items():
            stop = start + len(proposals)
            scene_shapes, existence = shape_scores[start:stop], probabilities[start:stop]
            start = stop
            candidate_values: dict[tuple[int, str], set[str]] = {}
            for caption, label in captions_by_image.get(key, ()):
                if not label or not caption or caption.category != "counting" or caption.number is None:
                    continue
                descriptor = caption.subject
                if descriptor.shape not in classes or descriptor.color or bool(descriptor.size) == bool(descriptor.material):
                    continue
                shape_probability = scene_shapes[:, classes[descriptor.shape]] * existence
                if ((shape_probability >= 0.28) & (shape_probability < 0.76)).any():
                    continue
                indices = np.flatnonzero(shape_probability >= 0.76)
                if not len(indices) or caption.number not in (0, len(indices)):
                    continue
                attribute = "size" if descriptor.size else "material"
                value = getattr(descriptor, attribute)
                if not caption.number:
                    value = next(other for other in ATTRIBUTE_VALUES[attribute] if other != value)
                for index in indices:
                    if (key, index, attribute) not in confirmed:
                        candidate_values.setdefault((index, attribute), set()).add(value)
            for (index, attribute), values in candidate_values.items():
                if len(values) == 1:
                    self._attribute_samples(
                        training, attribute, proposals[index], next(iter(values)), 0.55,
                    )

    def _proposals_for(self, image_paths):
        cached = {
            key: self.training_proposals[key]
            for key, path in image_paths.items()
            if key in self.training_paths and self.training_paths[key] == path
        }
        missing = {key: path for key, path in image_paths.items() if key not in cached}
        proposals = {**cached, **self._extract_all(missing)}
        return {key: proposals[key] for key in image_paths}

    def _classify(self, proposals):
        output = {key: [] for key in proposals}
        flattened = [(key, item) for key, items in proposals.items() for item in items]
        if not flattened:
            return output
        features = np.stack([item.features for _, item in flattened])
        modeled = {attribute: model.predict_proba(features) for attribute, model in self.models.items()}
        confidence = self._confidence([item for _, item in flattened])
        for index, (key, item) in enumerate(flattened):
            detection = item.detection
            probabilities = {}
            for attribute in ATTRIBUTE_VALUES:
                prior = getattr(detection, attribute)
                if attribute not in modeled:
                    probabilities[attribute] = prior.copy()
                    continue
                learned = dict(zip(self.models[attribute].classes_, modeled[attribute][index]))
                probabilities[attribute] = {
                    value: 0.1 * probability + 0.9 * float(learned.get(value, 0))
                    for value, probability in prior.items()
                }
            output[key].append(
                DetectedObject(
                    x=detection.x,
                    y=detection.y,
                    depth=detection.depth,
                    width=detection.width,
                    height=detection.height,
                    confidence=float(confidence[index]),
                    **probabilities,
                )
            )
        return output

    def transform(self, image_paths: Mapping[str, str | Path]) -> dict[str, list[DetectedObject]]:
        return self._classify(self._proposals_for(image_paths))
