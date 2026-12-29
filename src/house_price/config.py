"""Typed access to ``config/default.yaml`` with validation.

The YAML file is the single source of truth for seeds, folds, thresholds
and tuning budgets (rule R3: no magic numbers in code).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 42,
    "n_jobs": 2,
    "paths": {
        "train": "data/train.csv",
        "test": "data/test.csv",
        "artifacts": "artifacts",
        "reports": "reports",
    },
    "evaluation": {
        "holdout_fraction": 0.20,
        "repeated_cv": {"repeats": 3, "n_splits": 5},
        "ablation_cv_splits": 5,
        "conformal_alpha": 0.10,
    },
    "preprocessing": {
        "onehot_min_frequency": 5,
        "outlier_rule": {"enabled": False, "grlivarea_gt": 4000, "saleprice_lt": 300000},
    },
    "tuning": {"inner_cv_splits": 3, "n_iter": {}},
    "champion": {"name": "hist_gradient_boosting", "params": {}, "stacking": False},
}


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg = _deep_merge(DEFAULT_CONFIG, {})
    if path is not None and Path(path).exists():
        with open(path) as fh:
            loaded = yaml.safe_load(fh) or {}
        cfg = _deep_merge(cfg, loaded)
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    if not (0 < float(cfg["evaluation"]["holdout_fraction"]) < 0.5):
        raise ValueError("evaluation.holdout_fraction must be in (0, 0.5)")
    rcv = cfg["evaluation"]["repeated_cv"]
    if int(rcv["n_splits"]) < 2 or int(rcv["repeats"]) < 1:
        raise ValueError("repeated_cv needs n_splits>=2 and repeats>=1")
    if not (0 < float(cfg["evaluation"]["conformal_alpha"]) < 0.5):
        raise ValueError("conformal_alpha must be in (0, 0.5)")
    rule = cfg["preprocessing"]["outlier_rule"]
    if float(rule["saleprice_lt"]) <= 0 or float(rule["grlivarea_gt"]) <= 0:
        raise ValueError("outlier_rule thresholds must be positive (raw dollars / sq ft)")
    if int(cfg["preprocessing"]["onehot_min_frequency"]) < 0:
        raise ValueError("onehot_min_frequency must be >= 0")


def repo_root(config_path: str | Path | None = None) -> Path:
    """Best-effort repo root: cwd if it looks like the repo, else config parent."""
    cwd = Path.cwd()
    if (cwd / "config" / "default.yaml").exists() or (cwd / "pyproject.toml").exists():
        return cwd
    if config_path is not None:
        return Path(config_path).resolve().parent.parent
    return cwd
