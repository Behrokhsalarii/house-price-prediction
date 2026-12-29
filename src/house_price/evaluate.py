"""Dollar-first metrics, fold-CV evaluation, bias-by-group and conformal intervals.

Primary metrics are always reported in original dollars (after inverse
``log1p`` with clipping at >= 0) and labelled with their evaluation
protocol by the caller (rule R2). Log-scale RMSLE is secondary.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)

from .data import raw_scale_outlier_mask

LOG_CLIP_FLOOR = 0.0


def dollar_predictions(y_pred_log: np.ndarray) -> np.ndarray:
    return np.clip(np.expm1(np.asarray(y_pred_log, dtype=float)), LOG_CLIP_FLOOR, None)


def compute_metrics(y_true_usd: np.ndarray, y_pred_usd: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true_usd, dtype=float)
    y_pred = np.clip(np.asarray(y_pred_usd, dtype=float), 0, None)
    rmsle = float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2)))
    return {
        "rmse_usd": float(root_mean_squared_error(y_true, y_pred)),
        "mae_usd": float(mean_absolute_error(y_true, y_pred)),
        "median_ae_usd": float(median_absolute_error(y_true, y_pred)),
        "rmsle": rmsle,
        "r2_usd": float(r2_score(y_true, y_pred)),
        "mean_signed_error_usd": float(np.mean(y_pred - y_true)),
    }


def evaluate_cv(
    make_estimator,
    X: pd.DataFrame,
    y_usd: pd.Series,
    splits,
    *,
    experiment: str,
    model: str,
    protocol: str,
    target: str = "log1p",
    outlier_rule: dict | None = None,
) -> list[dict]:
    """Fit a fresh clone per fold; outlier rule (if any) filters TRAIN folds only.

    ``target`` is "log1p" (fit on log1p(SalePrice)) or "raw". Metrics are
    always computed in dollars on *all* validation rows (never filtered).
    """
    rows = []
    y_values = y_usd.to_numpy(dtype=float)
    y_fit_all = np.log1p(y_values) if target == "log1p" else y_values
    for fold, (tr_idx, va_idx) in enumerate(splits):
        start = time.perf_counter()
        est = make_estimator()
        if outlier_rule and outlier_rule.get("enabled"):
            mask = raw_scale_outlier_mask(
                X.iloc[tr_idx].assign(SalePrice=y_values[tr_idx]),
                grlivarea_gt=float(outlier_rule["grlivarea_gt"]),
                saleprice_lt=float(outlier_rule["saleprice_lt"]),
            ).to_numpy()
            fit_idx = tr_idx[~mask]
        else:
            fit_idx = tr_idx
        est.fit(X.iloc[fit_idx], y_fit_all[fit_idx])
        pred = est.predict(X.iloc[va_idx])
        pred_usd = dollar_predictions(pred) if target == "log1p" else np.clip(pred, 0, None)
        metrics = compute_metrics(y_values[va_idx], pred_usd)
        rows.append(
            {
                "experiment": experiment,
                "model": model,
                "protocol": protocol,
                "fold": fold,
                "n_train": int(len(fit_idx)),
                "n_valid": int(len(va_idx)),
                "runtime_sec": time.perf_counter() - start,
                **metrics,
            }
        )
    return rows


def summarize(rows: list[dict] | pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(rows) if not isinstance(rows, pd.DataFrame) else rows
    metric_cols = ["rmse_usd", "mae_usd", "median_ae_usd", "rmsle", "r2_usd"]
    records = []
    for (exp, model, proto), grp in df.groupby(["experiment", "model", "protocol"]):
        rec = {"experiment": exp, "model": model, "protocol": proto, "n_folds": int(len(grp))}
        for col in metric_cols:
            rec[f"{col}_mean"] = float(grp[col].mean())
            rec[f"{col}_std"] = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
        # approximately-normal 95% CI half-width on fold-mean RMSE (labelled as such)
        rec["rmse_usd_ci95_halfwidth"] = (
            float(1.96 * rec["rmse_usd_std"] / np.sqrt(len(grp))) if len(grp) > 1 else 0.0
        )
        rec["runtime_sec_mean"] = (
            float(grp["runtime_sec"].mean()) if "runtime_sec" in grp else np.nan
        )
        records.append(rec)
    return pd.DataFrame(records)


def paired_rmse_difference(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Paired per-fold RMSE difference (a - b) with a normal-approx 95% CI."""
    merged = a.merge(b, on=["experiment", "fold"], suffixes=("_a", "_b"))
    diff = (merged["rmse_usd_a"] - merged["rmse_usd_b"]).to_numpy(dtype=float)
    if len(diff) < 2:
        return {
            "mean_diff_usd": float(np.mean(diff)) if len(diff) else np.nan,
            "ci95": (np.nan, np.nan),
        }
    half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
    return {
        "mean_diff_usd": float(diff.mean()),
        "ci95": (float(diff.mean() - half), float(diff.mean() + half)),
    }


def bias_by_group(y_true_usd, y_pred_usd, groups: pd.Series, group_name: str) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "group": np.asarray(groups),
            "error_usd": np.asarray(y_pred_usd) - np.asarray(y_true_usd),
            "abs_error_usd": np.abs(np.asarray(y_pred_usd) - np.asarray(y_true_usd)),
        }
    )
    return (
        frame.groupby("group", as_index=False)
        .agg(
            n=("error_usd", "size"),
            mean_signed_error_usd=("error_usd", "mean"),
            mae_usd=("abs_error_usd", "mean"),
        )
        .assign(group_var=group_name)
    )


def conformal_qhat(abs_residuals_log: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile on the log-price scale (finite-sample correct)."""
    r = np.sort(np.asarray(abs_residuals_log, dtype=float))
    n = len(r)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(r, level, method="higher"))


def conformal_intervals_usd(
    y_pred_log: np.ndarray, qhat_log: float
) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(y_pred_log, dtype=float)
    lo = np.clip(np.expm1(pred - qhat_log), 0, None)
    hi = np.clip(np.expm1(pred + qhat_log), 0, None)
    return lo, hi


def oof_predictions(
    make_estimator, X: pd.DataFrame, y_usd: pd.Series, splits, outlier_rule: dict | None = None
) -> np.ndarray:
    """Out-of-fold log-scale predictions (each row predicted by a fold that never saw it)."""
    y_values = y_usd.to_numpy(dtype=float)
    oof = np.full(len(y_values), np.nan)
    for tr_idx, va_idx in splits:
        est = make_estimator()
        fit_idx = tr_idx
        if outlier_rule and outlier_rule.get("enabled"):
            mask = raw_scale_outlier_mask(
                X.iloc[tr_idx].assign(SalePrice=y_values[tr_idx]),
                grlivarea_gt=float(outlier_rule["grlivarea_gt"]),
                saleprice_lt=float(outlier_rule["saleprice_lt"]),
            ).to_numpy()
            fit_idx = tr_idx[~mask]
        est.fit(X.iloc[fit_idx], np.log1p(y_values[fit_idx]))
        oof[va_idx] = est.predict(X.iloc[va_idx])
    if np.isnan(oof).any():
        raise ValueError("OOF predictions incomplete - splits do not cover all rows")
    return oof


def clone_estimator(est):
    return clone(est)
