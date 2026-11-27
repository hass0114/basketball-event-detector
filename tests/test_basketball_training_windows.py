"""CPU checks for variable temporal windows and configurable validation IoU."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from basketball_windows import Windows, evaluate
from src.td17_model import TouchdownBoundaryTransformer, frame_targets


class Echo(torch.nn.Module):
    def forward(self, x):
        return x[:, :, :3]


class WindowTests(unittest.TestCase):
    def make_game(self, size):
        n = 83
        features = np.random.default_rng(42).normal(size=(n, 512)).astype("float32")
        stamps = np.arange(n) / 2
        intervals = [dict(start_sec=5., end_sec=9.)]
        targets, mask = frame_targets(stamps, intervals, [])
        starts = np.unique(np.r_[np.arange(0, n - size + 1, 8), n - size])
        return dict(features=features, stamps=stamps, intervals=intervals,
                    targets=targets, mask=mask, starts=starts)

    def test_windows_cover_and_reconstruct_all_frames(self):
        for size in (16, 32, 50):
            with self.subTest(size=size):
                game = self.make_game(size)
                dataset = Windows({"game": game}, ["game"], size)
                for i in range(len(dataset)):
                    self.assertEqual(dataset[i][0].shape, (size, 512))
                metrics, probabilities, _ = evaluate(
                    Echo(), DataLoader(dataset, batch_size=3), {"game": game},
                    ["game"], torch.device("cpu"), torch.ones(3))
                expected = torch.from_numpy(game["features"][:, :3]).sigmoid().numpy()
                np.testing.assert_allclose(probabilities["game"], expected, atol=1e-7)
                self.assertTrue(np.isfinite(metrics["loss"]))

    def test_iou_controls_primary_metric(self):
        game = self.make_game(32)
        loader = DataLoader(Windows({"game": game}, ["game"], 32), batch_size=3)
        # Intersection 2.5 / union 5.5 = 0.4545: passes .40, fails .50.
        prediction = [dict(start_sec=6.5, end_sec=10.5, confidence=.9)]
        with patch("basketball_windows.decode_intervals", return_value=prediction):
            for cutoff, expected in ((.4, 1.), (.5, 0.)):
                metrics, _, _ = evaluate(Echo(), loader, {"game": game}, ["game"],
                                         torch.device("cpu"), torch.ones(3), cutoff)
                self.assertEqual(metrics["best"]["iou_threshold"], cutoff)
                self.assertEqual(metrics["best"]["f1"], expected)
                self.assertEqual(metrics["best"]["metrics_iou_05"]["f1"], 0.)

    def test_32_step_model_backward(self):
        model = TouchdownBoundaryTransformer(num_layers=3, window_size=32)
        output = model(torch.randn(2, 32, 512))
        self.assertEqual(output.shape, (2, 32, 3))
        output.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
