"""Check the optional object ResNet, logical count semantics and packaging."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import nbformat
import numpy as np
from scipy.special import expit
import torch
from torch import nn

from build_notebook import build_notebook
from captions import parse_caption
from cnn_vision import CnnSceneVision, PatchCNN
from error_reference import CONFIG
from experiment import _classifier_schedule, _vision_schedule
from resnet_vision import ResNet18PatchCNN
from solve import count_distribution, symmetrize


class ResNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_compact_default_preserves_exact_initial_model(self):
        center, scale = np.zeros(8), np.ones(8)
        with torch.random.fork_rng():
            torch.manual_seed(19)
            old = PatchCNN(8, center, scale, geometry_channels=True).eval()
            torch.manual_seed(19)
            current = CnnSceneVision(cnn_width=8, cnn_geometry=True, cnn_device="cpu")
            new = current._new_cnn_model(center, scale).eval()
        for key in old.state_dict():
            torch.testing.assert_close(new.state_dict()[key], old.state_dict()[key], rtol=0, atol=0)
        pixels, geometry = torch.randn(2, 4, 48, 48), torch.randn(2, 8)
        torch.testing.assert_close(new(pixels, geometry), old(pixels, geometry), rtol=0, atol=0)

    def test_resnet_inputs_outputs_and_gradients_for_mask_and_geometry_modes(self):
        for coordinates in (False, True):
            model = ResNet18PatchCNN(8, np.zeros(8), np.ones(8), coordinates)
            self.assertEqual(model.encoder.conv1.in_channels, 7 if coordinates else 4)
            self.assertEqual(model.encoder.conv1.stride, (1, 1))
            self.assertIsInstance(model.encoder.maxpool, nn.Identity)
            self.assertTrue(all(len(getattr(model.encoder, f"layer{i}")) == 2 for i in range(1, 5)))
            pixels = torch.randn(2, 4, 48, 48, requires_grad=True)
            geometry = torch.randn(2, 8, requires_grad=True)
            output = model(pixels, geometry)
            self.assertEqual(output.shape, (2, 7))
            output.square().mean().backward()
            for gradient in (pixels.grad, geometry.grad, model.encoder.conv1.weight.grad):
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(float(gradient.abs().sum()), 0)
            model.eval()
            self.assertEqual(model(pixels[:1], geometry[:1]).shape, (1, 7))

    def test_no_external_weights_are_requested(self):
        from torchvision.models import resnet18
        with patch("resnet_vision.resnet18", wraps=resnet18) as builder:
            model = ResNet18PatchCNN(8, np.zeros(8), np.ones(8))
        builder.assert_called_once_with(weights=None)
        self.assertGreater(sum(p.numel() for p in model.parameters()), 10_000_000)

    def test_search_preserves_reference_then_compares_two_resnet_views(self):
        schedule = _vision_schedule(True, resnet_search=True)
        self.assertEqual(len(schedule), 4)
        for index, branch in enumerate(CONFIG["branches"]):
            vision, strengths = schedule[index]
            self.assertEqual({**vision, "refine_strength": strengths[0]}, branch["vision"])
            candidate = schedule[index + 2][0]
            self.assertEqual(candidate["cnn_backbone"], "resnet18")
            for key in ("encoder", "variant", "cnn_geometry", "cnn_contact", "augmentation"):
                self.assertEqual(vision[key], candidate[key])
        self.assertEqual(_classifier_schedule(resnet_search=True), CONFIG["branches"][0]["classifiers"])

    def test_packaged_notebook_embeds_resnet_and_forwards_flag(self):
        root = Path(__file__).resolve().parent
        document = build_notebook(root, resnet=True)
        nbformat.validate(nbformat.from_dict(document))
        sources = {cell["id"]: "".join(cell["source"]) for cell in document["cells"]}
        self.assertIn("RESNET_SEARCH = True", sources["configuration"])
        self.assertIn("FINAL_BACKEND = 'gpu'", sources["configuration"])
        self.assertIn('command.append("--resnet-search")', sources["run"])
        self.assertIn("weights=None", sources["resnet_vision"])
        self.assertIn("resnet_dependency_probe = resnet18(weights=None)", sources["setup"])
        self.assertIn('"resnet_vision.py"', sources["replay_cache"])
        for cell in document["cells"]:
            if cell["cell_type"] == "code":
                text = "".join(cell["source"])
                compile(text.split("\n", 1)[1] if text.startswith("%%writefile") else text,
                        cell["id"], "exec")
        locked = json.loads(json.dumps(CONFIG))
        locked["branches"][0]["vision"]["cnn_backbone"] = "resnet18"
        replay = build_notebook(root, locked_config=locked)
        settings = "".join(next(c for c in replay["cells"] if c["id"] == "configuration")["source"])
        self.assertIn("'cnn_backbone': 'resnet18'", settings)
        self.assertIn("MODE = 'submission'", settings)

    def test_spatial_count_parser_distribution_and_twin_comparison(self):
        query = parse_caption("there are exactly five objects to the right of the purple cylinder",
                              "spatial_counting")
        self.assertIsNotNone(query)
        self.assertEqual(query.number, 5)
        self.assertEqual(query.relation, "right")
        self.assertEqual(query.reference.color, "purple")
        self.assertEqual(query.reference.shape, "cylinder")
        np.testing.assert_allclose(count_distribution(np.array([.9, .8, .2])),
                                   [.016, .212, .628, .144], rtol=0, atol=1e-12)
        logits = symmetrize(np.array([2., -1.]), {0: 1, 1: 0})
        self.assertEqual(logits[0], -logits[1])
        self.assertAlmostEqual(float(expit(logits).sum()), 1.)

    def test_invalid_backbones_and_learning_rates_fail_before_training(self):
        for options in (dict(cnn_backbone="unknown"), dict(cnn_lr=0), dict(cnn_lr=float("nan"))):
            with self.assertRaises(ValueError):
                CnnSceneVision(**options)


if __name__ == "__main__":
    unittest.main()
