"""Explainability: permutation importance (held-out) + optional SHAP.

SHAP is association, not causation. It is computed on the *transformed*
feature matrix for a single tree/boosting model; for a stacked champion the
package explains the best single tree surrogate instead and says so.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance


def permutation_importance_pipeline(
    pipeline, X: pd.DataFrame, y_log: np.ndarray, *, n_repeats: int = 3, seed: int = 42
) -> pd.DataFrame:
    """Permutation importance on RAW input columns, scored on held-out rows."""
    result = permutation_importance(
        pipeline,
        X,
        y_log,
        n_repeats=n_repeats,
        random_state=seed,
        scoring="neg_root_mean_squared_error",
    )
    return (
        pd.DataFrame(
            {
                "feature": list(X.columns),
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def shap_summary_for_tree(pipeline, X_sample: pd.DataFrame, out_png: str | Path) -> dict:
    """Best-effort SHAP beeswarm on transformed features. Returns a status dict."""
    try:
        import matplotlib.pyplot as plt
        import shap  # type: ignore[import-not-found]
    except ImportError as exc:
        return {
            "status": "skipped",
            "reason": f"shap not installed ({exc}); install with pip install '.[explain]'",
        }
    try:
        transformed = pipeline[:-1].transform(X_sample)
        # ColumnTransformer.get_feature_names_out() is the reliable route
        # (Pipeline-level propagation trips over generic x0.. names inside
        # numeric sub-pipelines); fall back to generic names if unavailable.
        try:
            raw_names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
        except Exception:  # noqa: BLE001
            raw_names = [f"feature_{i}" for i in range(transformed.shape[1])]
        names = [n.split("__", 1)[-1] for n in raw_names]
        model = pipeline[-1]
        explainer = shap.Explainer(model, transformed)
        shap_values = explainer(transformed)
        try:
            shap_values.feature_names = names
        except Exception:  # noqa: BLE001 - labels are cosmetic
            pass
        plt.figure(figsize=(10, 6))
        shap.plots.beeswarm(shap_values, max_display=20, show=False)
        plt.tight_layout()
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_png, dpi=150)
        plt.close()
        return {"status": "ok", "path": str(out_png), "features": list(names[:5])}
    except Exception as exc:  # noqa: BLE001 - explainability must never break delivery
        return {
            "status": "skipped",
            "reason": f"SHAP failed for this model type: {type(exc).__name__}: {exc}",
        }


def refreshed_clone(pipeline):
    return clone(pipeline)
