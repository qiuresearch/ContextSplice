"""Collect aggregated evaluation metrics from training folders into one dataframe."""
import re
from pathlib import Path

import pandas as pd
import yaml

SPLIT_NAMES = ("train", "val", "test")
AGG_SUFFIX = "_agg_metrics.yaml"
# <run_name>_<YYYY-MM-DD>_<HH-MM-SS>[_<wandb id>]
LEGACY_RE = re.compile(r"^pangolin_test_(?P<subset>[a-z-]+?)(?:_epoch-\d+)?$")
FOLDER_RE = re.compile(r"^(?P<run_name>.+?)_(?P<date>\d{4}-\d{2}-\d{2})_(?P<time>\d{2}-\d{2}-\d{2})(?:_(?P<run_id>\w+))?$")


_Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)  # C loader: metrics files are large


def _load_yaml(path):
    with open(path) as f:
        return yaml.load(f, Loader=_Loader) or {}


def parse_folder_name(name):
    """Split '[model].[dataset].[subset]_[run tag]' into its fields."""
    m = FOLDER_RE.match(name)
    run_name, info = (m["run_name"], m.groupdict()) if m else (name, {})
    parts = run_name.split(".", 2)
    parts += [None] * (3 - len(parts))
    return {
        "folder": name,
        "run_name": run_name,
        "model": parts[0],
        "train_dataset": parts[1],
        "train_subset": parts[2],
        "run_tag": "_".join(filter(None, (info.get("date"), info.get("time"), info.get("run_id")))) or None,
        "run_date": info.get("date"),
        "run_time": info.get("time"),
        "run_id": info.get("run_id"),
    }


def train_config_fields(train_yaml):
    """Select information of interest from a training folder's train.yaml."""
    if not train_yaml.exists():
        return {}
    cfg = _load_yaml(train_yaml)
    ds, model, dm = (cfg.get(k) or {} for k in ("dataset", "model", "datamodule"))
    opt = (cfg.get("litrun") or {}).get("optimizer") or {}
    trainer = (cfg.get("litrun") or {}).get("trainer") or {}
    return {
        "tissue_types": ds.get("tissue_types"),
        "val_tissue_types": ds.get("val_tissue_types"),
        "tissue_mode": ds.get("tissue_mode"),
        "dataset_type": ds.get("type"),
        "split_seed": ds.get("split_seed"),
        "train_path": ds.get("train_path"),
        "tissue_embedding_path": ds.get("tissue_embedding_path"),
        "model_type": model.get("type"),
        "loss": model.get("loss"),
        "loss_scale_cls": model.get("loss_scale_cls"),
        "loss_scale_psi": model.get("loss_scale_psi"),
        "dropout": model.get("dropout"),
        "train_batch_size": dm.get("train_batch_size"),
        "seed": (cfg.get("litrun") or {}).get("seed"),
        "lr": opt.get("lr"),
        "max_epochs": trainer.get("max_epochs"),
    }


def parse_metrics_name(filename):
    """Return (eval_dataset, eval_subset, eval_split) from a metrics file name."""
    stem = filename[: -len(AGG_SUFFIX)]
    if stem in SPLIT_NAMES:
        return None, None, stem
    legacy = LEGACY_RE.match(stem)  # e.g. pangolin_test_heart_epoch-043
    if legacy:
        return "pangolin", legacy["subset"], None
    dataset, _, subset = stem.partition(".")
    return (dataset, subset or None, None) if "." in stem else (None, None, None)


def load_metrics_df(ckpt_dir="checkpoints"):
    """One row per *_agg_metrics.yaml file under <ckpt_dir>/<training folder>/.

    Metric fields become columns (list fields stay as lists); folder-name fields,
    selected train.yaml fields and eval dataset/subset/split are added.
    """
    rows = []
    for folder in sorted(p for p in Path(ckpt_dir).iterdir() if p.is_dir()):
        base = {**parse_folder_name(folder.name), **train_config_fields(folder / "train.yaml")}
        for path in sorted(folder.glob("*" + AGG_SUFFIX)):
            ds, subset, split = parse_metrics_name(path.name)
            rows.append({
                **base,
                "metrics_file": path.name,
                "eval_dataset": ds,
                "eval_subset": subset,
                "eval_split": split,
                **_load_yaml(path),
            })
    return pd.DataFrame(rows)
