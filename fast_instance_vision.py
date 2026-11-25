"""One shared, parallel object extraction pass and a train-only splitter teacher."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import multiprocessing
from time import perf_counter

import numpy as np
from scipy import ndimage as ndi

from augmentation import contact_patches, object_patch
from instance_data import harvest_donors, pack_region, restore_map
from instance_splitter import InstanceSplitter, split_mask
from instance_vision import InstanceSceneVision
from vision import COLORS, PROPOSAL_VIEWS, SceneVision, _add_context, _pixel_colors, _proposal, _read_rgb


class _RawVision(SceneVision):
    def _split_component(self, mask, view):
        return [mask] if self.whole_components else super()._split_component(mask, view)


_RAW_WORKER = None


def _init_raw(background, threshold, options, whole):
    global _RAW_WORKER
    _RAW_WORKER = _RawVision(**options)
    _RAW_WORKER.background = background
    _RAW_WORKER.background_threshold = threshold
    _RAW_WORKER.whole_components = whole


def _raw_image(path):
    return _RAW_WORKER._extract(path, training=False)


class FastInstanceVision(InstanceSceneVision):
    def __init__(self, bootstrap_scenes=1000, process_workers=4, **kwargs):
        self.bootstrap_scenes = bootstrap_scenes
        self.process_workers = process_workers
        super().__init__(**kwargs)

    def _raw_all(self, paths, whole):
        options = dict(seed=self.seed, workers=1, max_regions=self.max_regions,
                       variant=self.variant, patch_size=0, retain_support=True)
        if self.process_workers > 1 and len(paths) >= 24:
            with ProcessPoolExecutor(
                max_workers=self.process_workers, mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_raw,
                initargs=(self.background, self.background_threshold, options, whole),
            ) as pool:
                return dict(zip(paths, pool.map(_raw_image, paths.values(), chunksize=16)))
        local = _RawVision(**options)
        local.background, local.background_threshold = self.background, self.background_threshold
        local.whole_components = whole
        return {key: local._extract(path) for key, path in paths.items()}

    def fit(self, image_paths, captions_by_image=None):
        if not captions_by_image:
            raise ValueError("Labeled training captions are required")
        started = perf_counter()
        self.splitter = None
        self.models.clear()
        self._labels.clear()
        self.cnn = None
        self.existence_model = None
        self.supervision_counts.clear()
        self._fit_background(image_paths)
        keys = list(image_paths)
        rng = np.random.default_rng(self.seed)
        chosen = rng.permutation(len(keys))[:min(self.bootstrap_scenes, len(keys))]
        boot = {keys[int(i)]: image_paths[keys[int(i)]] for i in chosen}
        self.training_paths = boot
        self.training_proposals = self._raw_all(boot, whole=False)
        self._fit_existence(captions_by_image)
        SceneVision._fit_attributes(self, captions_by_image)
        donors = harvest_donors(self.training_proposals, boot, captions_by_image,
                               self.models.get("shape"), self.seed)
        self.splitter = InstanceSplitter(**self.instance_options).fit(donors, self.background, self.workers)
        self.instance_report = {"splitter_training": self.splitter.report, "extractions": [],
                                "bootstrap_scenes": len(boot)}
        self.models.clear()
        self._labels.clear()
        self.existence_model = None
        self.training_paths = dict(image_paths)
        self.training_proposals = self._extract_all(image_paths, training=True)
        self._fit_existence(captions_by_image)
        self._fit_attributes(captions_by_image)
        print(f"Shared vision fit: {perf_counter()-started:.1f}s", flush=True)
        return self

    def _extract_all(self, image_paths, training=False):
        if not image_paths:
            return {}
        started = perf_counter()
        raw = self._raw_all(image_paths, whole=self.splitter is not None)
        if self.splitter is None:
            return raw
        flattened = [(key, p) for key, items in raw.items() for p in items]
        result = {key: [] for key in image_paths}
        view = PROPOSAL_VIEWS[self.variant]
        report = dict(images=len(image_paths), training=bool(training), components=len(flattened),
                      split_components=0, rejected_partitions=0)
        colors_split = Counter()

        @lru_cache(maxsize=256)
        def arrays(key):
            rgb = _read_rgb(image_paths[key])
            colors, _, _ = _pixel_colors(rgb)
            residual = np.abs(rgb-self.background).max(-1)
            edges = ndi.gaussian_gradient_magnitude(rgb.mean(-1), sigma=.8) if view.gray_edges else None
            return rgb, colors, residual, edges

        for start in range(0, len(flattened), self.splitter.batch_size):
            records, pixels = [], []
            for key, parent in flattened[start:start+self.splitter.batch_size]:
                rgb = arrays(key)[0]
                left, top, right, bottom = parent.bounds
                full_mask = np.zeros(rgb.shape[:2], dtype=bool)
                full_mask[top:bottom, left:right] = parent.support
                value, frame, _ = pack_region(rgb.astype(np.uint8), full_mask, self.splitter.side)
                fy, fx, height, width, *_ = frame
                records.append((key, parent, frame, full_mask[fy:fy+height, fx:fx+width]))
                pixels.append(value)
            maps, counts = self.splitter.predict(pixels)
            for j, (key, parent, frame, mask) in enumerate(records):
                rgb, color_map, residual, edges = arrays(key)
                top, left, height, width, *_ = frame
                boundary, heat = [restore_map(p, frame) for p in maps[j]]
                regions = split_mask(mask, boundary, heat, counts[j], self.splitter.threshold)
                color_index = COLORS.index(max(parent.detection.color, key=parent.detection.color.get))
                # _extract added context; remove it before the single final context calculation.
                parent.detection.confidence /= 1 - .86 * np.clip((parent.features[-2]-.30)/.70, 0, 1)
                parent.features = parent.features[:-2].copy()
                children = None
                if len(regions) > 1:
                    crop = np.s_[top:top+height, left:left+width]
                    options = dict(y_start=top, x_start=left, image_shape=rgb.shape[:2],
                                   rgb=rgb[crop], pixel_colors=color_map[crop], residual=residual[crop],
                                   background=self.background[crop], color_index=color_index,
                                   min_area=min(15, view.color_area if color_index else view.gray_area),
                                   edge_strength=edges[crop] if edges is not None and color_index == 0 else None,
                                   allow_fragments=True)
                    children = [_proposal(region, **options) for region in regions]
                    if any(p is None for p in children):
                        children = None
                        report["rejected_partitions"] += 1
                if children is None:
                    children, regions = [parent], [mask]
                else:
                    report["split_components"] += 1
                    colors_split[COLORS[color_index]] += 1
                for child, region in zip(children, regions):
                    child.patch = object_patch(rgb, region, top, left, self.patch_size)
                    cl, ct, cr, cb = child.bounds
                    child.support = region[ct-top:cb-top, cl-left:cr-left].astype(np.uint8)
                    result[key].append(child)
        for key, items in result.items():
            _add_context(items)
            items.sort(key=lambda p:p.detection.confidence, reverse=True)
            result[key] = items[:self.max_regions]
            if training and self.contact_training:
                contact_patches(arrays(key)[0], result[key], self.patch_size)
            else:
                for p in result[key]:
                    p.support = None
        report.update(split_by_color=dict(colors_split), output_regions=sum(map(len, result.values())),
                      seconds=round(perf_counter()-started,2))
        self.instance_report["extractions"].append(report)
        print(f"Shared objects: {report}", flush=True)
        return result
