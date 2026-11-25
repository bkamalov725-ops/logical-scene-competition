"""Check actual augmentation semantics and exact differentiable predicates."""

import json
from pathlib import Path
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from captions import Caption, ObjectFilter
from cnn_vision import _augment
from hard_views import degrade_resolution, isolate_objects, occlude_objects
from scene_cnn import bernoulli_error, pack_queries, truth_probabilities


class HardLogicTests(unittest.TestCase):
    def setUp(self):
        self.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    def tearDown(self):
        torch.set_num_threads(self.previous_threads)

    def test_isolated_view_contains_only_target_and_neutral_background(self):
        pixels = torch.full((12, 4, 48, 48), -0.8)
        pixels[:, 3] = 0
        pixels[:, :3, 10:38, 12:36] = torch.tensor([0.8, -0.5, -0.3])[None, :, None, None]
        pixels[:, 3, 10:38, 12:36] = 1
        before = pixels.clone()
        isolated, chosen = isolate_objects(pixels, torch.Generator().manual_seed(7), probability=1.)
        self.assertTrue(chosen.all())
        np.testing.assert_array_equal(isolated[:, 3].numpy(), pixels[:, 3].numpy())
        support = pixels[:, 3:4].bool().expand(-1, 3, -1, -1)
        torch.testing.assert_close(isolated[:, :3][support], pixels[:, :3][support], rtol=0, atol=0)
        self.assertTrue(torch.allclose(isolated[:, 0, 0, 0], isolated[:, 1, 0, 0]))
        self.assertTrue(torch.allclose(isolated[:, 1, 0, 0], isolated[:, 2, 0, 0]))
        self.assertLess(float(isolated[:, :3][~support].abs().max()), 0.101)
        torch.testing.assert_close(pixels, before, rtol=0, atol=0)

    def test_occlusion_changes_rgb_and_keeps_correct_visible_target_mask(self):
        pixels = torch.zeros(64, 4, 48, 48)
        pixels[:, 0, 7:41, 8:40] = 1
        pixels[:, 3, 7:41, 8:40] = 1
        donors = torch.zeros_like(pixels)
        donors[:, 2, 6:42, 6:42] = 1
        donors[:, 3, 6:42, 6:42] = 1
        output, fraction, active = occlude_objects(pixels, donors, torch.Generator().manual_seed(7), probability=1.)
        self.assertGreater(int(active.sum()), 20)
        self.assertTrue((fraction[active] >= 0.35).all() and (fraction[active] <= 0.88).all())
        self.assertTrue((output[:, 3] <= pixels[:, 3]).all())
        retained = output[:, 3].sum((1, 2)) / pixels[:, 3].sum((1, 2))
        torch.testing.assert_close(retained, fraction)
        self.assertGreater(float(output[active, 2].sum()), 0.)
        unchanged, _, accepted = occlude_objects(pixels, donors, torch.Generator().manual_seed(7),
                                                  probability=1., eligible_mask=torch.zeros(64, dtype=torch.bool))
        self.assertFalse(accepted.any())
        torch.testing.assert_close(unchanged, pixels, rtol=0, atol=0)

    def test_resolution_degradation_changes_pixels_without_losing_mask(self):
        pixels = torch.rand(8, 4, 48, 48)
        pixels[:, 3] = 0
        pixels[:, 3, 8:40, 8:40] = 1
        output, used = degrade_resolution(pixels, torch.Generator().manual_seed(11), probability=1.)
        self.assertTrue(used.all())
        self.assertEqual(output.shape, pixels.shape)
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue((output[:, 3].sum((1, 2)) > 12).all())
        self.assertGreater(float((output[:, :3] - pixels[:, :3]).abs().mean()), 0.1)

    def test_exact_scene_probabilities_include_count_correlation_and_binding(self):
        red_cube = ObjectFilter(color="red", shape="cube")
        blue_sphere = ObjectFilter(color="blue", shape="sphere")
        cubes, spheres = ObjectFilter(shape="cube"), ObjectFilter(shape="sphere")
        queries = [
            Caption("attribute", red_cube), Caption("negation", red_cube, negated=True),
            Caption("binding", red_cube, blue_sphere), Caption("binding", red_cube, red_cube),
            Caption("counting", cubes, number=1),
            Caption("comparison", cubes, spheres, comparison="gt"),
            Caption("comparison", cubes, spheres, comparison="eq"),
            Caption("comparison", cubes, spheres, comparison="lt"),
            Caption("comparison", ObjectFilter(), red_cube, comparison="gt"),
        ]
        packed = [torch.from_numpy(item) for item in pack_queries([[(query, 1) for query in queries]])]
        colors = torch.zeros(1, 2, 8)
        colors[0, 0, 1], colors[0, 1, 6] = 1, 1
        shapes = torch.tensor([[[0.6, 0.4, 0.0], [0.7, 0.3, 0.0]]], requires_grad=True)
        material = torch.tensor([[[1., 0.], [1., 0.]]])
        size = torch.tensor([[[1., 0.], [1., 0.]]])
        probabilities = torch.cat((colors, shapes, material, size), dim=-1)
        actual = truth_probabilities(probabilities, torch.ones(1, 2), packed[:-2])
        expected = torch.tensor([[0.6, 0.4, 0.18, 0.6, 0.46, 0.42, 0.46, 0.12, 1.]])
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        loss = F.binary_cross_entropy(actual * (1 - 2e-6) + 1e-6, torch.ones_like(actual))
        loss.backward()
        self.assertTrue(torch.isfinite(shapes.grad).all())
        self.assertGreater(float(shapes.grad.abs().sum()), 0.)

    def test_legacy_crop_augmentation_is_identical_when_new_option_is_disabled(self):
        source = Path(__file__).resolve().parent
        notebook = json.loads((source / "logical_scene_instance_boundaries_T4x2.ipynb").read_text(encoding="utf-8"))
        code = "".join(next(cell for cell in notebook["cells"] if cell["id"] == "cnn_vision")["source"]).split("\n", 1)[1]
        namespace = {"__name__": "_legacy_cnn_augmentation_test"}
        exec(compile(code, "archived_cnn_vision.py", "exec"), namespace)
        pixels = torch.rand(6, 4, 48, 48)
        for contact in (None, torch.tensor([True, False, False, True, False, True])):
            old = namespace["_augment"](pixels, torch.Generator().manual_seed(748), contact)
            new = _augment(pixels, torch.Generator().manual_seed(748), contact)
            torch.testing.assert_close(new, old, rtol=0, atol=0)

    def test_scene_loss_is_finite_and_differentiable_under_autocast(self):
        probability = torch.tensor([0., 0.1, 0.5, 0.9, 1.], requires_grad=True)
        truth = torch.tensor([1., 0., 1., 1., 0.])
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            actual = bernoulli_error(probability, truth)
        expected = F.binary_cross_entropy(probability * (1 - 2e-6) + 1e-6, truth, reduction="none")
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        self.assertEqual(actual.dtype, torch.float32)
        actual.mean().backward()
        self.assertTrue(torch.isfinite(probability.grad).all())


if __name__ == "__main__":
    unittest.main()
