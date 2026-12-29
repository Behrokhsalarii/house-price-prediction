"""Honest stacking via sklearn's StackingRegressor (clone-safe, no globals).

Base learners are full leakage-free pipelines. The meta-learner is fitted
by sklearn exclusively on out-of-fold base predictions inside each outer
training fold, and the stacked pipeline itself is judged by outer CV in
experiment E8. If it does not beat the best single model beyond fold noise,
``experiments.py`` ships the simpler single model instead (rule R8).
"""

from __future__ import annotations

from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import RidgeCV

from .models import MODEL_SPECS, build_model
from .preprocessing import make_pipeline


def build_stacking(
    base_names: list[str],
    tuned_params: dict[str, dict] | None = None,
    *,
    seed: int = 42,
    n_jobs: int = 2,
    min_frequency: int = 5,
    inner_cv: int = 5,
    meta: str = "ridge_cv",
) -> StackingRegressor:
    tuned_params = tuned_params or {}
    estimators = []
    for name in base_names:
        kind = MODEL_SPECS[name]["kind"]
        model = build_model(name, tuned_params.get(name, {}), seed=seed, n_jobs=n_jobs)
        estimators.append((name, make_pipeline(model, kind=kind, min_frequency=min_frequency)))
    if meta == "ridge_cv":
        meta_estimator = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0])
    else:
        raise ValueError(f"Unknown meta learner {meta!r}; expected 'ridge_cv'")
    return StackingRegressor(
        estimators=estimators,
        final_estimator=meta_estimator,
        cv=inner_cv,
        passthrough=False,
        n_jobs=n_jobs,
    )
