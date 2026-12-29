"""Model registry: baselines first, then tuned finalists (rule in report §3).

Tree boosters do NOT use fixed 3000-tree guesses. ``n_estimators`` is a tuned
parameter selected by inner 3-fold CV inside a fixed, logged budget
(``config/default.yaml:tuning``) — the functional equivalent of early
stopping when a booster is fitted through a pure sklearn Pipeline without
an eval-set. HistGradientBoosting additionally uses native internal
validation early stopping. KernelRidge always sits behind PowerTransformer
+ RobustScaler (the ``kernel`` preprocessing branch).
"""

from __future__ import annotations

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge

# name -> (preprocessing kind, default params, one-line rationale)
MODEL_SPECS: dict[str, dict] = {
    "dummy_median": {"kind": "tree", "params": {}, "role": "baseline: median predictor"},
    "ridge": {"kind": "linear", "params": {"alpha": 1.0}, "role": "baseline/finalist: linear"},
    "elastic_net": {
        "kind": "linear",
        "params": {"alpha": 0.01, "l1_ratio": 0.2, "max_iter": 5000},
        "role": "finalist: sparse linear",
    },
    "huber": {
        "kind": "linear",
        "params": {"alpha": 0.01, "max_iter": 500},
        "role": "ablation E3: robust linear",
    },
    "kernel_ridge": {
        "kind": "kernel",
        "params": {"kernel": "rbf", "alpha": 1.0, "gamma": 0.01},
        "role": "finalist: scaled kernel (never unscaled)",
    },
    "random_forest": {
        "kind": "tree",
        "params": {"n_estimators": 400, "min_samples_leaf": 2, "max_features": 0.6},
        "role": "baseline: bagged trees",
    },
    "extra_trees": {
        "kind": "tree",
        "params": {"n_estimators": 400, "min_samples_leaf": 2, "max_features": 0.6},
        "role": "baseline: extremely randomized trees",
    },
    "hist_gradient_boosting": {
        "kind": "tree",
        "params": {
            "learning_rate": 0.05,
            "max_iter": 500,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 10,
        },
        "role": "baseline/finalist: histogram GB (native early stopping)",
    },
    "gradient_boosting_huber": {
        "kind": "tree",
        "params": {"loss": "huber", "learning_rate": 0.05, "n_estimators": 400, "max_depth": 3},
        "role": "ablation E3: robust GBDT",
    },
    "xgboost": {
        "kind": "tree",
        "params": {
            "n_estimators": 800,
            "learning_rate": 0.03,
            "max_depth": 4,
            "subsample": 0.85,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        },
        "role": "finalist: XGBoost",
    },
    "lightgbm": {
        "kind": "tree",
        "params": {
            "n_estimators": 800,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "subsample": 0.85,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
        },
        "role": "finalist: LightGBM",
    },
    "catboost": {
        "kind": "tree",
        "params": {"iterations": 600, "learning_rate": 0.03, "depth": 6, "l2_leaf_reg": 3.0},
        "role": "finalist: CatBoost (kept only if it earns its runtime)",
    },
}

BASELINE_MODELS = [
    "dummy_median",
    "ridge",
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
]
FINALIST_MODELS = [
    "ridge",
    "elastic_net",
    "kernel_ridge",
    "hist_gradient_boosting",
    "xgboost",
    "lightgbm",
    "catboost",
]

# Fixed randomized-search candidate lists (sampled without replacement,
# seeded, budget in config). Every value here is a *candidate*, never a result.
SEARCH_SPACES: dict[str, dict[str, list]] = {
    "ridge": {"alpha": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]},
    "elastic_net": {
        "alpha": [0.0003, 0.001, 0.003, 0.01, 0.03],
        "l1_ratio": [0.1, 0.3, 0.5, 0.8],
    },
    "kernel_ridge": {
        "kernel": ["rbf", "polynomial"],
        "alpha": [0.1, 0.3, 1.0, 3.0],
        "gamma": [0.003, 0.01, 0.03],
    },
    "hist_gradient_boosting": {
        "learning_rate": [0.02, 0.04, 0.06, 0.1],
        "max_iter": [300, 600, 1000],
        "max_leaf_nodes": [15, 31, 63],
        "min_samples_leaf": [10, 20, 40],
        "l2_regularization": [0.0, 0.1, 1.0],
    },
    "xgboost": {
        "n_estimators": [400, 800, 1200],
        "learning_rate": [0.015, 0.03, 0.05],
        "max_depth": [3, 4, 5],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "reg_lambda": [1.0, 5.0],
        "reg_alpha": [0.0, 0.1],
    },
    "lightgbm": {
        "n_estimators": [400, 800, 1200],
        "learning_rate": [0.015, 0.03, 0.05],
        "num_leaves": [15, 31, 63],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "reg_lambda": [1.0, 5.0],
        "min_child_samples": [10, 20, 40],
    },
    "catboost": {
        "iterations": [400, 800, 1200],
        "learning_rate": [0.015, 0.03, 0.05],
        "depth": [4, 6, 8],
        "l2_leaf_reg": [3.0, 7.0, 15.0],
    },
}


def build_model(name: str, params: dict | None = None, *, seed: int = 42, n_jobs: int = 2):
    """Instantiate a registered estimator with merged params (lazy booster imports)."""
    if name not in MODEL_SPECS:
        raise KeyError(f"Unknown model {name!r}; registry has {sorted(MODEL_SPECS)}")
    merged = {**MODEL_SPECS[name]["params"], **(params or {})}

    if name == "dummy_median":
        return DummyRegressor(strategy=merged.get("strategy", "median"))
    if name == "ridge":
        return Ridge(random_state=seed, **merged)
    if name == "elastic_net":
        return ElasticNet(random_state=seed, **merged)
    if name == "huber":
        return HuberRegressor(**merged)
    if name == "kernel_ridge":
        from sklearn.kernel_ridge import KernelRidge

        return KernelRidge(**merged)
    if name == "random_forest":
        return RandomForestRegressor(n_jobs=n_jobs, random_state=seed, **merged)
    if name == "extra_trees":
        return ExtraTreesRegressor(n_jobs=n_jobs, random_state=seed, **merged)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=30,
            random_state=seed,
            **merged,
        )
    if name == "gradient_boosting_huber":
        return GradientBoostingRegressor(random_state=seed, **merged)
    if name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(n_jobs=n_jobs, random_state=seed, tree_method="hist", **merged)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(n_jobs=n_jobs, random_state=seed, verbose=-1, **merged)
    if name == "catboost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            random_seed=seed, verbose=0, thread_count=n_jobs, allow_writing_files=False, **merged
        )
    raise AssertionError(name)  # unreachable; registry guard above
