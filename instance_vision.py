"""Color components -> learned visible instances -> CNN object attributes."""

from collections import Counter
from functools import lru_cache

import numpy as np
from scipy import ndimage as ndi

from augmentation import ImageVariant, contact_patches, object_patch, partial_object_masks, reference_background
from cnn_vision import CnnSceneVision
from instance_data import harvest_donors, pack_region, restore_map
from instance_splitter import InstanceSplitter, split_mask
from vision import COLORS, PROPOSAL_VIEWS, SceneVision, _add_context, _pixel_colors, _proposal, _read_rgb


class InstanceSceneVision(CnnSceneVision):
    def __init__(self, instance_epochs=20, instance_samples=6144, instance_width=16,
                 instance_side=80, instance_batch_size=128, instance_threshold=0.65, **kwargs):
        super().__init__(retain_support=True, **kwargs)
        self.splitter = None
        self.instance_options = dict(
            seed=self.seed, device=str(self.device), epochs=instance_epochs, samples=instance_samples,
            width=instance_width, side=instance_side, batch_size=instance_batch_size,
            threshold=instance_threshold,
        )
        self.instance_report = {"extractions": []}

    def _split_component(self, mask, view):
        # The teacher uses existing proposals. Once learned, the new CNN sees the
        # complete same-color component before any geometric heuristic splits it.
        return [mask] if self.splitter is not None else super()._split_component(mask, view)

    def fit(self, image_paths, captions_by_image=None):
        if not captions_by_image:
            raise ValueError("Instance learning requires training caption supervision")
        self.splitter = None
        self.instance_report = {"extractions": []}
        self.models.clear()
        self._labels.clear()
        self.cnn = None
        self.existence_model = None
        self.supervision_counts.clear()
        originals = {key: path for key, path in image_paths.items() if not isinstance(path, ImageVariant)}
        self._fit_background(originals)
        self.training_paths = originals
        self.training_proposals = SceneVision._extract_all(self, originals, training=False)
        self._fit_existence(captions_by_image)
        # Cheap weak attribute teachers filter the pseudo-object bank. The patch
        # classifier is trained once, after the learned instance masks are ready.
        SceneVision._fit_attributes(self, captions_by_image)
        donors = harvest_donors(
            self.training_proposals, originals, captions_by_image,
            self.models.get("shape"), self.seed,
        )
        self.splitter = InstanceSplitter(**self.instance_options).fit(donors, self.background, self.workers)
        self.instance_report["splitter_training"] = self.splitter.report
        self.models.clear()
        self._labels.clear()
        self.existence_model = None
        self.training_paths = dict(image_paths)
        self.training_proposals = self._extract_all(image_paths, training=True)
        self._fit_existence(captions_by_image)
        self._fit_attributes(captions_by_image)
        return self

    def _extract_all(self, image_paths, training=False):
        if not image_paths:
            return {}
        if self.splitter is None:
            return SceneVision._extract_all(self, image_paths, training=training)
        raw = SceneVision._extract_all(self, image_paths, training=False)
        flattened = [(key, proposal) for key, proposals in raw.items() for proposal in proposals]
        result = {key: [] for key in image_paths}
        report = dict(images=len(image_paths), training=bool(training), components=len(flattened),
                      split_components=0, count_multiple_proposals=0, rejected_partitions=0)
        color_splits = Counter()
        view = PROPOSAL_VIEWS[self.variant]

        @lru_cache(maxsize=8)
        def scene_arrays(key):
            path = image_paths[key]
            rgb = _read_rgb(path)
            background, _ = reference_background(self.background, self.background_threshold, path)
            residual = np.abs(rgb - background).max(axis=-1)
            colors, _, _ = _pixel_colors(rgb)
            edges = ndi.gaussian_gradient_magnitude(rgb.mean(-1), sigma=0.8) if view.gray_edges else None
            return rgb, background, residual, colors, edges

        for start in range(0, len(flattened), self.splitter.batch_size):
            records, inputs = [], []
            for key, item in flattened[start:start + self.splitter.batch_size]:
                rgb = scene_arrays(key)[0]
                mask = np.zeros(rgb.shape[:2], dtype=bool)
                left, top, right, bottom = item.bounds
                mask[top:bottom, left:right] = item.support
                pixels, frame, _ = pack_region(rgb.astype(np.uint8), mask, self.splitter.side)
                fy, fx, height, width, *_ = frame
                records.append((key, item, frame, mask[fy:fy + height, fx:fx + width].copy()))
                inputs.append(pixels)
            maps, counts = self.splitter.predict(inputs)
            for index, (key, parent, frame, mask) in enumerate(records):
                rgb, background, residual, colors, edges = scene_arrays(key)
                top, left, height, width, *_ = frame
                crop = np.s_[top:top + height, left:left + width]
                boundary, heat = [restore_map(probability, frame) for probability in maps[index]]
                report["count_multiple_proposals"] += int(counts[index].argmax() > 0)
                regions = split_mask(mask, boundary, heat, counts[index], self.splitter.threshold)
                color_index = COLORS.index(max(parent.detection.color, key=parent.detection.color.get))
                parameters = dict(
                    y_start=top, x_start=left, image_shape=rgb.shape[:2],
                    rgb=rgb[crop], pixel_colors=colors[crop], residual=residual[crop],
                    background=background[crop], color_index=color_index,
                    min_area=min(15, view.color_area if color_index else view.gray_area),
                    edge_strength=edges[crop] if edges is not None and color_index == 0 else None,
                    allow_fragments=len(regions) > 1,
                )
                children = [_proposal(region, **parameters) for region in regions]
                if any(child is None for child in children):
                    report["rejected_partitions"] += int(len(regions) > 1)
                    regions = [mask]
                    parameters["allow_fragments"] = False
                    children = [_proposal(mask, **parameters)]
                if len(regions) > 1:
                    report["split_components"] += 1
                    color_splits[COLORS[color_index]] += 1
                for region, child in zip(regions, children):
                    if child is None:
                        continue
                    child.patch = object_patch(rgb, region, top, left, self.patch_size)
                    if training and self.partial_objects and not isinstance(image_paths[key], ImageVariant):
                        seed = self.seed + child.bounds[0] * 1447 + child.bounds[1] * 733
                        partials = [_proposal(partial, **parameters) for partial in partial_object_masks(region, seed)]
                        child.partial_features = tuple(partial.features for partial in partials if partial is not None)
                    if training and self.contact_training and not isinstance(image_paths[key], ImageVariant):
                        cl, ct, cr, cb = child.bounds
                        child.support = region[ct - top:cb - top, cl - left:cr - left].astype(np.uint8)
                    result[key].append(child)
        for key, proposals in result.items():
            _add_context(proposals)
            proposals.sort(key=lambda item: item.detection.confidence, reverse=True)
            result[key] = proposals[:self.max_regions]
            if training and self.contact_training and not isinstance(image_paths[key], ImageVariant):
                contact_patches(scene_arrays(key)[0], result[key], self.patch_size)
        report.update(split_by_color=dict(color_splits), output_regions=sum(map(len, result.values())))
        self.instance_report["extractions"].append(report)
        print(f"Instance masks: {len(image_paths)} scenes, {len(flattened)} color components, "
              f"{report['split_components']} learned splits, {report['output_regions']} output regions", flush=True)
        return result
