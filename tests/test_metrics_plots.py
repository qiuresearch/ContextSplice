import unittest
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.metrics_plots import plot_cross_tissue_heatmaps


class CrossTissueHeatmapTest(unittest.TestCase):
    def test_cells_remain_square_for_wide_and_tall_matrices(self):
        for rows, columns in ((5, 30), (30, 5)):
            with self.subTest(rows=rows, columns=columns):
                df = pd.DataFrame(
                    [(f"run{i}", f"tissue{j}", 0.5) for i in range(rows) for j in range(columns)],
                    columns=["train_subset", "eval_subset", "first"],
                )
                fig = plot_cross_tissue_heatmaps(df, ["first"] * 4, ncols=1, cell=0.5)
                try:
                    fig.canvas.draw()
                    for ax in fig.axes[:4]:
                        bounds = ax.get_window_extent()
                        self.assertGreater(bounds.width / columns, 15)
                        self.assertAlmostEqual(bounds.width / columns, bounds.height / rows, delta=1)
                finally:
                    plt.close(fig)

    def test_small_tissue_set_has_room_for_plot_labels(self):
        df = pd.DataFrame(
            [(f"fold{i}", tissue, 0.5) for i in range(5) for tissue in ("brain", "heart")],
            columns=["train_subset", "eval_subset", "first"],
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig = plot_cross_tissue_heatmaps(df, ["first"], ncols=1, cell=0.5)
        try:
            self.assertFalse(any("Tight layout not applied" in str(w.message) for w in caught))
        finally:
            plt.close(fig)

    def test_orders_both_axes_by_first_metric_diagonal(self):
        df = pd.DataFrame([
            ("a", "a", 0.8, 0.1), ("a", "a", 1.0, 0.1), ("a", "b", 0.0, 0.9),
            ("b", "a", 1.0, 0.9), ("b", "b", 0.2, 0.9),
            ("c", "a", 1.0, 0.9), ("a", "c", 1.0, 0.9),
            ("a", "d", 1.0, 0.9),
        ], columns=["train_subset", "eval_subset", "first", "second"])
        fig = plot_cross_tissue_heatmaps(df, ["first", "second"], cell=2)
        try:
            for ax in fig.axes[:2]:
                self.assertEqual([tick.get_text() for tick in ax.get_yticklabels()], ["a", "b", "c"])
                self.assertEqual([tick.get_text() for tick in ax.get_xticklabels()], ["a", "b", "c", "d"])
        finally:
            plt.close(fig)

    def test_unmatched_axes_keep_mean_order(self):
        df = pd.DataFrame([
            ("run1", "a", 0.1), ("run1", "b", 0.2),
            ("run2", "a", 0.9), ("run2", "b", 0.8),
        ], columns=["train_subset", "eval_subset", "first"])
        fig = plot_cross_tissue_heatmaps(df, ["first"], ncols=1, cell=2)
        try:
            ax = fig.axes[0]
            self.assertEqual([tick.get_text() for tick in ax.get_yticklabels()], ["run2", "run1"])
            self.assertEqual([tick.get_text() for tick in ax.get_xticklabels()], ["a", "b"])
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
