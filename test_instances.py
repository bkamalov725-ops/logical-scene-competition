"""Behavior checks for visible instance targets, partitioning and packaging."""

import json
from pathlib import Path
import sys
import types
import unittest

import nbformat
import numpy as np
from scipy import ndimage as ndi
import torch

from build_notebook import build_notebook
from experiment import _classifier_schedule, _vision_schedule
from instance_data import Donor, OverlapComposer, pack_region, restore_map, target_maps
from instance_splitter import BoundaryCNN, _loss, split_mask
from vision import SceneVision


def overlapping_labels():
    yy, xx = np.indices((64, 80))
    labels = np.zeros((64, 80), dtype=np.uint8)
    labels[(yy - 32) ** 2 + (xx - 27) ** 2 < 20 ** 2] = 1
    labels[(yy - 32) ** 2 + (xx - 50) ** 2 < 20 ** 2] = 2
    return labels


class InstanceTests(unittest.TestCase):
    def test_oracle_centers_and_boundaries_partition_same_color_overlap(self):
        labels = overlapping_labels()
        mask = labels > 0
        self.assertEqual(ndi.label(mask)[1], 1)
        boundary, heat = target_maps(labels).astype(float) / 255
        regions = split_mask(mask, boundary, heat, np.array([0.01, 0.97, 0.01, 0.01]))
        self.assertEqual(len(regions), 2)
        np.testing.assert_array_equal(regions[0] | regions[1], mask)
        self.assertFalse((regions[0] & regions[1]).any())
        ious = []
        for identifier in (1, 2):
            true = labels == identifier
            ious.append(max((true & part).sum() / (true | part).sum() for part in regions))
        self.assertGreater(min(ious), 0.90)

    def test_single_object_and_uncertain_count_preserve_the_whole_mask(self):
        labels = overlapping_labels()
        mask = labels > 0
        boundary, heat = target_maps(labels).astype(float) / 255
        for counts in ([0.95, 0.03, 0.01, 0.01], [0.30, 0.50, 0.10, 0.10]):
            regions = split_mask(mask, boundary, heat, np.asarray(counts), threshold=0.65)
            self.assertEqual(len(regions), 1)
            np.testing.assert_array_equal(regions[0], mask)
        single = (labels > 0).astype(np.uint8)
        self.assertEqual(target_maps(single)[0].sum(), 0)

    def test_component_crop_preserves_masks_and_coordinate_mapping(self):
        labels = overlapping_labels()
        rgb = np.full((*labels.shape, 3), 127, dtype=np.uint8)
        pixels, frame, scaled = pack_region(rgb, labels > 0, 80, labels)
        np.testing.assert_array_equal(pixels[3] > 0, scaled > 0)
        self.assertEqual(set(np.unique(scaled)), {0, 1, 2})
        restored = restore_map(pixels[3].astype(float) / 255, frame) > 0.5
        top, left, height, width, *_ = frame
        original = labels[top:top + height, left:left + width] > 0
        self.assertGreater((restored & original).sum() / (restored | original).sum(), 0.96)

    def test_different_colors_are_separate_before_the_shape_classifier(self):
        yy, xx = np.indices((80, 100))
        rgb = np.full((80, 100, 3), 128, dtype=np.float32)
        rgb[(yy - 40) ** 2 + (xx - 35) ** 2 < 22 ** 2] = [190, 25, 25]
        rgb[(yy - 40) ** 2 + (xx - 60) ** 2 < 22 ** 2] = [25, 45, 190]
        from unittest.mock import patch
        vision = SceneVision(variant="recall", retain_support=True)
        vision.background = np.full_like(rgb, 128)
        vision.background_threshold = np.full(rgb.shape[:2], 12.)
        with patch("vision._read_rgb", return_value=rgb):
            objects = vision._extract("generated-overlap")
        colors = [max(item.detection.color, key=item.detection.color.get) for item in objects]
        self.assertEqual(sorted(colors), ["blue", "red"])

    def test_synthetic_overlap_generation_is_deterministic_and_contains_both_cases(self):
        yy, xx = np.indices((32, 32))
        mask = (yy - 16) ** 2 + (xx - 16) ** 2 < 13 ** 2
        donors = [Donor(np.full((32, 32, 3), [80 + color * 45, 35, 125], dtype=np.uint8),
                        mask.copy(), color, f"scene_{color}_{index}", "sphere", False)
                  for color in range(3) for index in range(4)]
        composer = OverlapComposer(donors, np.full((80, 80, 3), 128, dtype=np.uint8), side=64)
        first = composer.dataset(64, 42, workers=1)
        second = composer.dataset(64, 42, workers=3)
        for a, b in zip(first[:3], second[:3]):
            np.testing.assert_array_equal(a, b)
        self.assertGreater(first[3]["same_color_multiple"], 0)
        self.assertGreater(first[3]["count_histogram"][0], 0)
        self.assertGreater(first[3]["count_histogram"][1], 0)
        singles = first[1][first[2] == 0, 0]
        self.assertEqual(int(singles.sum()), 0)

    def test_both_dense_heads_and_the_count_head_receive_gradients(self):
        old_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(2)
            model = BoundaryCNN(8)
            pixels = torch.rand(3, 4, 64, 64)
            outputs = model(pixels)
            self.assertEqual(outputs[0].shape, (3, 2, 64, 64))
            self.assertEqual(outputs[1].shape, (3, 4))
            targets = torch.from_numpy(np.stack([target_maps(overlapping_labels()[:, 8:72])] * 3)).float() / 255
            loss = _loss(outputs, targets, torch.tensor([1, 1, 1]))
            loss.backward()
            for layer in (model.first[0], model.maps, model.count[-1]):
                self.assertTrue(torch.isfinite(layer.weight.grad).all())
                self.assertGreater(float(layer.weight.grad.abs().sum()), 0.)
        finally:
            torch.set_num_threads(old_threads)

    def test_notebook_embeds_four_profiles_and_offline_instance_sources(self):
        source = Path(__file__).resolve().parent
        document = build_notebook(source, instances=True)
        nbformat.validate(nbformat.from_dict(document))
        namespace = {}
        exec("".join(document["cells"][1]["source"]), namespace)
        self.assertTrue(namespace["INSTANCE_SEARCH"])
        self.assertEqual(namespace["FINAL_BACKEND"], "gpu")
        profiles = _vision_schedule(True, instance_search=True)
        self.assertEqual(len(profiles), 4)
        self.assertEqual([config["encoder"] for config, _ in profiles], ["cnn", "cnn", "instance", "instance"])
        self.assertEqual(len(_classifier_schedule(instance_search=True)), 2)
        for cell in document["cells"]:
            if cell["cell_type"] != "code":
                continue
            code = "".join(cell["source"])
            if code.startswith("%%writefile"):
                code = code.split("\n", 1)[1]
            compile(code, cell["id"], "exec")

    def test_existing_proposals_are_unchanged_when_instance_learning_is_disabled(self):
        source = Path(__file__).resolve().parent
        archived = json.loads((source / "logical_scene_geometry_T4x2.ipynb").read_text(encoding="utf-8"))
        code = "".join(next(cell for cell in archived["cells"] if cell["id"] == "vision")["source"]).split("\n", 1)[1]
        legacy = types.ModuleType("_legacy_scene_vision_regression")
        sys.modules[legacy.__name__] = legacy
        exec(compile(code, "archived_vision.py", "exec"), legacy.__dict__)
        paths = dict((str(path), path) for path in sorted((source / "data/train").glob("*.jpg"))[:16])
        if not paths:
            self.skipTest("Competition images are not included in Git; supply data/train locally")
        for variant in ("recall", "texture", "occlusion"):
            old = legacy.SceneVision(seed=42, workers=2, variant=variant)
            current = SceneVision(seed=42, workers=2, variant=variant)
            old.fit(paths)
            current.fit(paths)
            for path in list(paths.values())[:4]:
                a, b = old._extract(path), current._extract(path)
                self.assertEqual([item.bounds for item in a], [item.bounds for item in b])
                for left, right in zip(a, b):
                    np.testing.assert_array_equal(left.features, right.features)
                    self.assertEqual(left.detection.__dict__, right.detection.__dict__)


if __name__ == "__main__":
    unittest.main()
