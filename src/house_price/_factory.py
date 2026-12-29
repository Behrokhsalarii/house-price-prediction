"""Shared pipeline factory used by train/predict/experiments (no duplication)."""

from __future__ import annotations

from .models import MODEL_SPECS, build_model
from .preprocessing import make_pipeline
from .stacking import build_stacking


def make_champion_pipeline(
    name: str,
    params: dict | None = None,
    *,
    seed: int = 42,
    n_jobs: int = 2,
    min_frequency: int = 5,
    tuned_params: dict | None = None,
    stacking_bases: list[str] | None = None,
):
    """Build the (unfitted) champion estimator for ``name``.

    ``name == "stacking_ridge"`` builds the honest StackingRegressor;
    otherwise ``name`` is a registry model fitted on log1p(SalePrice).
    """
    if name == "stacking_ridge":
        bases = stacking_bases or ["ridge", "hist_gradient_boosting", "xgboost", "lightgbm"]
        return build_stacking(
            bases,
            tuned_params=tuned_params,
            seed=seed,
            n_jobs=n_jobs,
            min_frequency=min_frequency,
        )
    kind = MODEL_SPECS[name]["kind"]
    model = build_model(name, params, seed=seed, n_jobs=n_jobs)
    return make_pipeline(model, kind=kind, min_frequency=min_frequency)
