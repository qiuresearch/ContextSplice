"""Plot helpers for the metrics dataframe built by src.metrics_io."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def add_topk_scalar(df, field="topk_accuracy", k0=1.0):
    """Add column '<field>@k0=<k0>' picking the entry for a given k0 from list columns."""
    def pick(row):
        k0s, vals = row.get("k0"), row.get(field)
        if not isinstance(k0s, list) or not isinstance(vals, list) or k0 not in k0s:
            return np.nan
        return vals[k0s.index(k0)]
    col = f"{field}@k0={k0:g}"
    df[col] = df.apply(pick, axis=1)
    return df, col


def plot_cross_tissue_heatmaps(df, metrics, ncols=2, cell=0.38, row="train_subset", **heatmap_kw):
    """Heatmaps of training run (rows, `row` column) vs evaluation subset (columns), one per metric.

    Sorted by descending mean of the first metric; when rows and columns share
    labels (train tissue == eval tissue) both axes use the same order."""
    nrows = -(-len(metrics) // ncols)
    n = df[row].nunique()
    m = df["eval_subset"].nunique()
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * (m * cell + 2), nrows * (n * cell + 1.5)), squeeze=False)
    # order by mean of the first metric, shared by all panels
    ref = df.pivot_table(index=row, columns="eval_subset", values=metrics[0], aggfunc="mean")
    row_score, col_score = ref.mean(axis=1), ref.mean(axis=0)
    if set(row_score.index) & set(col_score.index):
        # same labels on both axes: use one common order so the diagonal lines up
        score = pd.concat([row_score, col_score], axis=1).mean(axis=1).sort_values(ascending=False)
        row_order = [t for t in score.index if t in row_score.index]
        col_order = [t for t in score.index if t in col_score.index]
    else:
        row_order = row_score.sort_values(ascending=False).index
        col_order = col_score.sort_values(ascending=False).index
    for ax, metric in zip(axes.flat, metrics):
        mat = df.pivot_table(index=row, columns="eval_subset", values=metric, aggfunc="mean")
        mat = mat.loc[row_order, col_order]
        sns.heatmap(mat, ax=ax, cmap="viridis", cbar_kws={"shrink": 0.7}, **heatmap_kw)
        ax.set_title(metric, fontsize=32)
        ax.set_xlabel("evaluated on", fontsize=28)
        ax.set_ylabel("trained on", fontsize=28)
        ax.tick_params(axis="both", labelsize=24)
        colorbar = ax.collections[0].colorbar
        if colorbar is not None:
            colorbar.ax.tick_params(labelsize=22)
    for ax in axes.flat[len(metrics):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def plot_split_metrics(df, metrics, ncols=3, label="train_subset"):
    """Grouped bars of train/val/test scalar metrics for each training run."""
    d = df[df["eval_split"].notna()]
    nrows = -(-len(metrics) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 6, nrows * 4), squeeze=False)
    for ax, metric in zip(axes.flat, metrics):
        mat = d.pivot_table(index=label, columns="eval_split", values=metric, aggfunc="mean")
        mat = mat[[c for c in ("train", "val", "test") if c in mat]]
        mat.plot.bar(ax=ax, width=0.8)
        ax.set(title=metric, xlabel="")
    for ax in axes.flat[len(metrics):]:
        ax.axis("off")
    fig.tight_layout()
    return fig
