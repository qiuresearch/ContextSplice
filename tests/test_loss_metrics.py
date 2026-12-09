import unittest

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

from src.loss_metrics import calc_benchmark, calc_metric


class ClassificationMetricsTest(unittest.TestCase):
    def setUp(self):
        self.preds = {
            "cls": torch.tensor([
                [[.8, .1, .2, .1], [.1, .7, .2, .4], [.1, .2, .6, .5]],
                [[.1, .7, .2, .8], [.2, .1, .6, .1], [.7, .2, .2, .1]],
            ]),
            "psi": torch.zeros(2, 4),
        }
        self.labels = {
            "cls": torch.tensor([[0, 1, 2, 1], [2, 0, 1, 0]]),
            "psi": torch.zeros(2, 4),
        }

    def test_aggregate_and_sample_metrics(self):
        aggregate = calc_benchmark(self.preds, self.labels)
        samples = calc_benchmark(self.preds, self.labels, exclude_dim=[0])
        for key, expected, sample_expected in (
            ("cls_precision", 0.6583333, [0.6269841, 0.6722222]),
            ("cls_recall", 0.66111106, [0.65000004, 0.68333334]),
            ("cls_f1", 0.65383786, [0.62477714, 0.67527914]),
        ):
            np.testing.assert_allclose(aggregate[key], expected, rtol=1e-6)
            np.testing.assert_allclose(samples[key], sample_expected, rtol=1e-6)

    def test_invalid_class_labels_are_rejected(self):
        for invalid in (
            torch.zeros((2, 4), dtype=torch.int32),
            torch.tensor([[-1, 0, 1, 2], [0, 1, 2, 0]]),
            torch.tensor([[3, 0, 1, 2], [0, 1, 2, 0]]),
        ):
            with self.subTest(dtype=invalid.dtype, labels=invalid.tolist()):
                with self.assertRaises(RuntimeError):
                    calc_metric(self.preds, {**self.labels, "cls": invalid})

    def test_noncontiguous_logits_with_last_class_dimension(self):
        logits = self.preds["cls"].log().movedim(1, -1)
        original = logits.clone()
        metrics = calc_metric(
            {"cls_logits": logits, "psi": self.preds["psi"]},
            self.labels,
            C_dim=-1,
            exclude_dim=[0],
        )
        np.testing.assert_allclose(metrics["cls_f1"], [0.62477714, 0.67527914], rtol=1e-6)
        torch.testing.assert_close(logits, original)

    def test_benchmark_avoids_large_integer_one_hot_allocation(self):
        labels = {
            "cls": torch.arange(8000).reshape(2, 4000) % 4,
            "psi": torch.zeros(2, 4000),
        }
        preds = {"cls": torch.full((2, 4, 4000), 0.25), "psi": torch.full((2, 4000), 0.5)}
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as profiler:
            calc_benchmark(preds, labels)
        largest_allocation = max(event.cpu_memory_usage for event in profiler.events())
        integer_one_hot_size = labels["cls"].numel() * preds["cls"].shape[1] * 8
        self.assertLess(largest_allocation, integer_one_hot_size)


if __name__ == "__main__":
    unittest.main()
