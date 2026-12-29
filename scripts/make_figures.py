#!/usr/bin/env python3
"""Generate every report figure + explainability outputs from real artifacts.

Reads only measured sources: data/*.csv, reports/metrics_cv.csv,
reports/metrics_summary.csv, reports/holdout*_predictions.csv,
reports/tuning_*.csv and reports/extrapolation_stress.csv. Permutation
importance / SHAP / PDP are computed with the shipped model refitted on the
Dev split and evaluated on the untouched hold-out rows (never on training
rows). Run: python scripts/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from house_price._factory import make_champion_pipeline  # noqa: E402
from house_price.config import load_config  # noqa: E402
from house_price.constants import TARGET_COL  # noqa: E402
from house_price.data import frozen_dev_holdout_split, load_csv, raw_scale_outlier_mask  # noqa: E402
from house_price.evaluate import dollar_predictions  # noqa: E402
from house_price.explain import permutation_importance_pipeline, shap_summary_for_tree  # noqa: E402

FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "axes.titlesize": 11, "axes.labelsize": 10})
BLUE, ORANGE, GREY = "#2563eb", "#ea580c", "#6b7280"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("figure:", name)


def main() -> None:
    cfg = load_config(ROOT / "config" / "default.yaml")
    train = load_csv(ROOT / "data" / "train.csv", is_train=True)
    dev_idx, hold_idx = frozen_dev_holdout_split(
        train[TARGET_COL], float(cfg["evaluation"]["holdout_fraction"]), int(cfg["seed"])
    )
    dev = train.iloc[dev_idx].reset_index(drop=True)
    hold = train.iloc[hold_idx].reset_index(drop=True)
    summ = pd.read_csv(ROOT / "reports" / "metrics_summary.csv")
    status: dict = {}

    # ---------------------------------------------------------- EDA figures
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(train[TARGET_COL] / 1000, bins=40, color=BLUE, alpha=0.85)
    ax.axvline(
        train[TARGET_COL].median() / 1000,
        color=ORANGE,
        ls="--",
        label=f"median ${train[TARGET_COL].median():,.0f}",
    )
    ax.set(
        title="SalePrice distribution (train, n=1460)", xlabel="Sale price ($000s)", ylabel="Houses"
    )
    ax.legend()
    save(fig, "eda_target.png")

    miss = train.isna().mean().mul(100).sort_values(ascending=False)
    miss = miss[miss > 0].head(18).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(miss.index, miss.values, color=BLUE)
    ax.set(
        title="Missing values are mostly semantic absence (data dictionary)",
        xlabel="% of train rows NaN",
    )
    save(fig, "eda_missing.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(train["GrLivArea"], train[TARGET_COL] / 1000, s=8, alpha=0.5, color=BLUE)
    out = train[(train["GrLivArea"] > 4000) & (train[TARGET_COL] < 300_000)]
    ax.scatter(
        out["GrLivArea"],
        out[TARGET_COL] / 1000,
        s=90,
        facecolors="none",
        edgecolors=ORANGE,
        linewidths=1.6,
        label=f"rule rows (Ids {', '.join(map(str, out['Id']))})",
    )
    ax.set(
        title="Living area vs price: the two rule outliers",
        xlabel="GrLivArea (sq ft)",
        ylabel="Sale price ($000s)",
    )
    ax.legend()
    save(fig, "eda_outliers.png")

    corr = (
        train.corr(numeric_only=True)[TARGET_COL]
        .drop(TARGET_COL)
        .abs()
        .sort_values(ascending=False)
        .head(12)
        .sort_values()
    )
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(corr.index, corr.values, color=BLUE)
    ax.set(title="Top |correlations| with SalePrice (train)", xlabel="|Pearson r|")
    save(fig, "eda_correlation.png")

    yearly = train.groupby("YrSold")[TARGET_COL].median() / 1000
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(yearly.index, yearly.values, marker="o", color=BLUE)
    ax.set(
        title="Median sale price by sale year (temporal drift context)",
        xlabel="YrSold",
        ylabel="Median price ($000s)",
    )
    save(fig, "eda_trend.png")

    hood = train.groupby("Neighborhood")[TARGET_COL].median().sort_values().tail(15) / 1000
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(hood.index, hood.values, color=BLUE)
    ax.set(title="Median price by neighborhood (top 15 of 25)", xlabel="Median price ($000s)")
    save(fig, "eda_neighborhood.png")

    # ---------------------------------------------------- methodology diagrams
    def box(ax, xy, text, fc):
        from matplotlib.patches import FancyBboxPatch

        ax.add_patch(FancyBboxPatch(xy, 2.1, 0.62, boxstyle="round,pad=0.06", fc=fc, ec=GREY))
        ax.text(xy[0] + 1.05, xy[1] + 0.31, text, ha="center", va="center", fontsize=8.5)

    fig, ax = plt.subplots(figsize=(11.5, 2.4))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 1.5)
    ax.axis("off")
    steps = [
        ("Raw CSV\ncontract check", "#dbeafe"),
        ("Row-wise features\n(stateless)", "#dbeafe"),
        ("Semantic imputer\nFIT ON TRAIN FOLD", "#fee2e2"),
        ("Ordinal (UNKNOWN-safe)\n+ one-hot", "#fee2e2"),
        ("Scaling branch\n(family-specific)", "#fee2e2"),
        ("Model", "#dcfce7"),
    ]
    bw, step = 1.62, 1.88
    for i, (txt, fc) in enumerate(steps):
        from matplotlib.patches import FancyBboxPatch

        x = 0.08 + i * step
        ax.add_patch(FancyBboxPatch((x, 0.45), bw, 0.62, boxstyle="round,pad=0.04", fc=fc, ec=GREY))
        ax.text(x + bw / 2, 0.76, txt, ha="center", va="center", fontsize=8.5)
        if i < len(steps) - 1:
            ax.annotate(
                "",
                xy=(x + bw + step - bw - 0.03, 0.76),
                xytext=(x + bw + 0.03, 0.76),
                arrowprops=dict(arrowstyle="->", color=GREY),
            )
    ax.set_title(
        "Leakage-free pipeline: red steps learn statistics from training-fold rows only",
        fontsize=11,
    )
    save(fig, "method_pipeline.png")

    fig, ax = plt.subplots(figsize=(10, 3.0))
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 2.2)
    ax.axis("off")
    box(ax, (0.1, 1.3), "Train 1460 rows", "#dbeafe")
    box(ax, (2.6, 1.55), "Dev 80% (1168)\ntuning + Repeated CV", "#dcfce7")
    box(ax, (2.6, 0.55), "Hold-out 20% (292)\nLOCKED", "#fee2e2")
    box(ax, (5.6, 1.55), "Inner tuning\n(3-fold, Dev only)", "#dbeafe")
    box(ax, (5.6, 0.55), "Judged ONCE\n(Dev-selected model)", "#fee2e2")
    box(ax, (8.4, 1.0), "Final refit\nALL train -> artifact", "#dcfce7")
    for a, b in [
        ((2.2, 1.6), (2.6, 1.85)),
        ((2.2, 1.3), (2.6, 0.85)),
        ((4.7, 1.85), (5.6, 1.85)),
        ((4.7, 0.85), (5.6, 0.85)),
        ((7.7, 1.85), (8.4, 1.3)),
        ((7.7, 0.85), (8.4, 1.3)),
    ]:
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color=GREY))
    ax.set_title(
        "Evaluation design: selection on Dev, one untouched hold-out judgment, then full refit"
    )
    save(fig, "method_evaluation.png")

    # ----------------------------------------------------------- results
    e7 = summ[summ["experiment"] == "E7"].sort_values("rmse_usd_mean")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(
        e7["model"],
        e7["rmse_usd_mean"] / 1000,
        yerr=e7["rmse_usd_ci95_halfwidth"] / 1000,
        color=BLUE,
        alpha=0.85,
        capsize=3,
    )
    ax.set(
        title="E7 finalists: Repeated 3×5-fold CV RMSE on Dev ($000s, 95% CI on fold means)",
        ylabel="RMSE ($000s)",
        xlabel="Model",
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    save(fig, "results_e7.png")

    shipped_pred = pd.read_csv(ROOT / "reports" / "holdout_shipped_predictions.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(
        shipped_pred["y_true_usd"] / 1000,
        shipped_pred["y_pred_usd"] / 1000,
        s=12,
        alpha=0.6,
        color=BLUE,
    )
    lim = [0, max(shipped_pred["y_true_usd"].max(), shipped_pred["y_pred_usd"].max()) / 1000]
    axes[0].plot(lim, lim, color=ORANGE, ls="--")
    axes[0].set(
        title="Hold-out: predicted vs actual (shipped)",
        xlabel="Actual ($000s)",
        ylabel="Predicted ($000s)",
    )
    resid = (shipped_pred["y_pred_usd"] - shipped_pred["y_true_usd"]) / 1000
    axes[1].scatter(shipped_pred["y_pred_usd"] / 1000, resid, s=12, alpha=0.6, color=BLUE)
    axes[1].axhline(0, color=ORANGE, ls="--")
    axes[1].set(
        title="Hold-out residuals (shipped)", xlabel="Predicted ($000s)", ylabel="Error ($000s)"
    )
    save(fig, "results_holdout.png")

    bias = pd.read_csv(ROOT / "reports" / "bias_by_price_decile_shipped.csv")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(bias["group"].astype(str), bias["mean_signed_error_usd"] / 1000, color=BLUE, alpha=0.85)
    ax.set(
        title="Shipped model: mean signed error by true-price decile (hold-out)",
        xlabel="Price decile",
        ylabel="Mean error ($000s)",
    )
    save(fig, "results_bias_decile.png")

    stress = pd.read_csv(ROOT / "reports" / "extrapolation_stress.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    for model, grp in stress.groupby("model"):
        ax.plot(grp["GrLivArea_synthetic"], grp["predicted_usd"] / 1000, marker="o", label=model)
    ax.set(
        title="Extrapolation stress (Dev-fitted): median house with GrLivArea scaled",
        xlabel="Synthetic GrLivArea (sq ft)",
        ylabel="Predicted ($000s)",
    )
    ax.legend(fontsize=8, ncol=2)
    save(fig, "results_stress.png")

    # tuning curves
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, model, col in zip(
        axes, ["ridge", "xgboost", "catboost"], [BLUE, ORANGE, "#16a34a"], strict=True
    ):
        path = ROOT / "reports" / f"tuning_{model}.csv"
        if path.exists():
            t = pd.read_csv(path)
            scores = -t.sort_values("rank_test_score")["mean_test_score"].to_numpy()
            ax.plot(scores, marker="o", ms=3, color=col)
            ax.set(
                title=f"{model}: inner-CV log-RMSE by trial",
                xlabel="Trial (rank order)",
                ylabel="log-RMSE",
            )
    save(fig, "results_tuning.png")

    # ------------------------------------------------------- explainability
    tuned = json.loads((ROOT / "reports" / "tuned_params.json").read_text())
    rule = cfg["preprocessing"]["outlier_rule"]
    pool = dev
    if rule.get("enabled"):
        mask = raw_scale_outlier_mask(dev, float(rule["grlivarea_gt"]), float(rule["saleprice_lt"]))
        pool = dev.loc[~mask]
    pipe = make_champion_pipeline(
        "catboost",
        tuned.get("catboost", {}),
        seed=int(cfg["seed"]),
        n_jobs=int(cfg["n_jobs"]),
        min_frequency=int(cfg["preprocessing"]["onehot_min_frequency"]),
    )
    pipe.fit(pool, np.log1p(pool[TARGET_COL].to_numpy(dtype=float)))
    y_hold_log = np.log1p(hold[TARGET_COL].to_numpy(dtype=float))
    perm = permutation_importance_pipeline(
        pipe, hold.drop(columns=[TARGET_COL]), y_hold_log, n_repeats=3, seed=int(cfg["seed"])
    )
    perm.to_csv(ROOT / "reports" / "permutation_importance.csv", index=False)
    top = perm.head(15).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh(top["feature"], top["importance_mean"], color=BLUE)
    ax.set(
        title="Permutation importance (shipped CatBoost, hold-out rows, log-RMSE drop)",
        xlabel="Decrease in neg-RMSE (log scale) when permuted",
    )
    save(fig, "explain_permutation.png")
    status["permutation_importance"] = {
        "status": "ok",
        "file": "reports/permutation_importance.csv",
    }

    shap_status = shap_summary_for_tree(
        pipe, hold.drop(columns=[TARGET_COL]), FIG / "explain_shap.png"
    )
    status["shap"] = shap_status
    print("SHAP:", shap_status)

    try:
        from sklearn.inspection import partial_dependence

        X_hold = hold.drop(columns=[TARGET_COL])
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for ax, feat in zip(axes, ["GrLivArea", "OverallQual"], strict=True):
            pd_result = partial_dependence(pipe, X_hold, [feat], grid_resolution=10, kind="average")
            xs = pd_result["grid_values"][0]
            ys = dollar_predictions(pd_result["average"][0])
            ax.plot(xs, ys / 1000, marker="o", color=BLUE)
            ax.set(title=f"PDP: {feat}", xlabel=feat, ylabel="Predicted price ($000s)")
        save(fig, "explain_pdp.png")
        status["partial_dependence"] = {"status": "ok", "file": "reports/figures/explain_pdp.png"}
    except Exception as exc:  # noqa: BLE001
        status["partial_dependence"] = {
            "status": "skipped",
            "reason": f"{type(exc).__name__}: {exc}",
        }
        print("PDP skipped:", exc)

    (ROOT / "reports" / "explainability_status.json").write_text(
        json.dumps(status, indent=2, default=str)
    )
    print("Done. Status:", json.dumps(status, default=str)[:400])


if __name__ == "__main__":
    main()
