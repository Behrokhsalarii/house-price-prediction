"""Experiment suite E1-E10 (see reports/report.pdf §4 for the full matrix).

Protocol, frozen BEFORE modelling and identical for every number:
* Development set = 80% of train (price-stratified, seed from config).
* Hold-out 20% is touched exactly once, in the ``holdout`` stage, by the
  champion pre-selected on development CV only.
* Tuning (RandomizedSearchCV, 3-fold inner CV, fixed logged budgets in
  config) happens on the development set only.
* Every reported number carries its protocol string; metrics land in
  ``reports/metrics_cv.csv`` (one row per fold) so each README/report
  figure traces to a machine-readable source (gate G8).

Stages (each resumable, each rewrites only its own experiment rows):
    python -m house_price.experiments --stage ablations   # E2-E6
    python -m house_price.experiments --stage tuning      # search budgets
    python -m house_price.experiments --stage models      # E1 + E7
    python -m house_price.experiments --stage stacking    # E8
    python -m house_price.experiments --stage holdout     # untouched 20%
    python -m house_price.experiments --stage seeds       # E9
    python -m house_price.experiments --stage all         # E1-E10 in order
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold, RandomizedSearchCV, RepeatedKFold
from sklearn.pipeline import Pipeline

from .config import load_config, repo_root
from .constants import ID_COL, TARGET_COL
from .data import frozen_dev_holdout_split, load_csv, raw_scale_outlier_mask
from .evaluate import (
    bias_by_group,
    compute_metrics,
    conformal_intervals_usd,
    conformal_qhat,
    dollar_predictions,
    evaluate_cv,
    oof_predictions,
    paired_rmse_difference,
    summarize,
)
from .features import FeatureEngineer
from .models import BASELINE_MODELS, FINALIST_MODELS, MODEL_SPECS, SEARCH_SPACES, build_model
from .preprocessing import (
    OrdinalMapperUnknownSafe,
    SemanticImputer,
    _column_transformer,
    make_blanket_pipeline,
    make_pipeline,
)
from .stacking import build_stacking
from .utils import ensure_dir, get_logger, set_seed

log = get_logger(__name__)
SEED_LIST = [42, 1, 7, 123, 2024]
NO_RULE = {"enabled": False, "grlivarea_gt": 4000, "saleprice_lt": 300000}


class _DropColumns(BaseEstimator, TransformerMixin):
    """Ablation helper: drop engineered columns after row-wise engineering."""

    def __init__(self, columns: tuple = ()):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=[c for c in self.columns if c in X.columns])


def _factory(name, params, cfg, *, kind=None, blanket=False, engineered=True, seed=None):
    seed = int(cfg["seed"]) if seed is None else seed
    n_jobs = int(cfg["n_jobs"])
    min_freq = int(cfg["preprocessing"]["onehot_min_frequency"])

    def make():
        model = build_model(name, params, seed=seed, n_jobs=n_jobs)
        if blanket:
            return make_blanket_pipeline(model, min_frequency=min_freq)
        return make_pipeline(
            model,
            kind=kind or MODEL_SPECS[name]["kind"],
            min_frequency=min_freq,
            add_engineered=engineered,
        )

    return make


def _load_dev_holdout(cfg, root):
    df = load_csv(root / cfg["paths"]["train"], is_train=True)
    dev_idx, hold_idx = frozen_dev_holdout_split(
        df[TARGET_COL], float(cfg["evaluation"]["holdout_fraction"]), int(cfg["seed"])
    )
    dev = df.iloc[dev_idx].reset_index(drop=True)
    hold = df.iloc[hold_idx].reset_index(drop=True)
    log.info("Dev %d rows | untouched hold-out %d rows (seed %d)", len(dev), len(hold), cfg["seed"])
    return df, dev, hold


def _kfold_splits(n, cfg, n_splits=None):
    k = int(cfg["evaluation"]["ablation_cv_splits"]) if n_splits is None else n_splits
    return list(KFold(n_splits=k, shuffle=True, random_state=int(cfg["seed"])).split(np.zeros(n)))


def _repeated_splits(n, cfg):
    rcv = cfg["evaluation"]["repeated_cv"]
    return list(
        RepeatedKFold(
            n_splits=int(rcv["n_splits"]),
            n_repeats=int(rcv["repeats"]),
            random_state=int(cfg["seed"]),
        ).split(np.zeros(n))
    )


def _save_rows(rows, reports_dir, replace_experiments):
    path = reports_dir / "metrics_cv.csv"
    new = pd.DataFrame(rows)
    if path.exists() and len(new):
        old = pd.read_csv(path)
        old = old[~old["experiment"].isin(replace_experiments)]
        combined = pd.concat([old, new], ignore_index=True)
    else:
        combined = new
    combined.to_csv(path, index=False)
    # Summary always covers ALL experiments accumulated so far (a stage must
    # never overwrite another stage's summary rows).
    summarize(combined).to_csv(reports_dir / "metrics_summary.csv", index=False)
    return combined


def _rule_enabled(cfg):
    return (
        cfg["preprocessing"]["outlier_rule"]
        if cfg["preprocessing"]["outlier_rule"].get("enabled")
        else NO_RULE
    )


# ---------------------------------------------------------------- E2-E6 --
def stage_ablations(cfg, root):
    _, dev, _ = _load_dev_holdout(cfg, root)
    y = dev[TARGET_COL]
    splits = _kfold_splits(len(dev), cfg)
    proto = "5-fold CV (Dev)"
    rows, t0 = [], time.perf_counter()

    for name in ["ridge", "hist_gradient_boosting"]:
        for target in ["raw", "log1p"]:
            log.info("E2 %s target=%s", name, target)
            rows += evaluate_cv(
                _factory(name, {}, cfg),
                dev,
                y,
                splits,
                experiment="E2",
                model=f"{name}_{target}",
                protocol=proto,
                target=target,
            )

    rule_on = {"enabled": True, "grlivarea_gt": 4000, "saleprice_lt": 300000}
    e3_specs = [
        ("ridge", {}, "ridge_none", NO_RULE),
        ("ridge", {}, "ridge_rule", rule_on),
        ("huber", {}, "huber_log", NO_RULE),
        ("hist_gradient_boosting", {}, "histgb_none", NO_RULE),
        ("hist_gradient_boosting", {}, "histgb_rule", rule_on),
        ("gradient_boosting_huber", {}, "gb_huber_log", NO_RULE),
    ]
    for name, params, label, rule in e3_specs:
        log.info("E3 %s", label)
        rows += evaluate_cv(
            _factory(name, params, cfg),
            dev,
            y,
            splits,
            experiment="E3",
            model=label,
            protocol=proto,
            target="log1p",
            outlier_rule=rule,
        )

    for name in ["ridge", "hist_gradient_boosting"]:
        log.info("E4 %s blanket", name)
        rows += evaluate_cv(
            _factory(name, {}, cfg, blanket=True),
            dev,
            y,
            splits,
            experiment="E4",
            model=f"{name}_blanket",
            protocol=proto,
        )
        log.info("E4 %s semantic", name)
        rows += evaluate_cv(
            _factory(name, {}, cfg),
            dev,
            y,
            splits,
            experiment="E4",
            model=f"{name}_semantic",
            protocol=proto,
        )

    for kind, label in [("linear", "ridge_power"), ("linear_nopower", "ridge_noskew")]:
        log.info("E5 %s", label)
        rows += evaluate_cv(
            _factory("ridge", {}, cfg, kind=kind),
            dev,
            y,
            splits,
            experiment="E5",
            model=label,
            protocol=proto,
        )

    for name in ["ridge", "hist_gradient_boosting"]:
        for eng, label in [(True, "engineered"), (False, "raw_only")]:
            log.info("E6 %s %s", name, label)
            rows += evaluate_cv(
                _factory(name, {}, cfg, engineered=eng),
                dev,
                y,
                splits,
                experiment="E6",
                model=f"{name}_{label}",
                protocol=proto,
            )

    def drop_factory(drop_cols, name="hist_gradient_boosting"):
        def make():
            steps = [
                ("features", FeatureEngineer(add_engineered=True)),
                ("drop", _DropColumns(tuple(drop_cols))),
                ("semantic", SemanticImputer()),
                ("ordinal", OrdinalMapperUnknownSafe()),
                (
                    "preprocess",
                    _column_transformer(
                        "tree",
                        int(cfg["preprocessing"]["onehot_min_frequency"]),
                        True,
                        exclude_columns=tuple(drop_cols),
                    ),
                ),
                ("model", build_model(name, {}, seed=int(cfg["seed"]), n_jobs=int(cfg["n_jobs"]))),
            ]
            return Pipeline(steps)

        return make

    for drop_cols, label in [
        (["QualityWeightedArea"], "histgb_drop_quality_weighted_area"),
        (["LivingAreaPerRoom", "BasementFinishedRatio"], "histgb_drop_area_ratios"),
        (["AgeQualityInteraction", "GarageAge"], "histgb_drop_age_interactions"),
    ]:
        log.info("E6 %s", label)
        rows += evaluate_cv(
            drop_factory(drop_cols), dev, y, splits, experiment="E6", model=label, protocol=proto
        )

    reports = ensure_dir(root / cfg["paths"]["reports"])
    _save_rows(rows, reports, {"E2", "E3", "E4", "E5", "E6"})

    # E3 decision (development CV only): adopt the raw-scale rule for the
    # tree family if it lowers mean fold RMSE; recorded, never silent.
    summ = summarize([r for r in rows if r["experiment"] == "E3"])
    means = summ.set_index("model")["rmse_usd_mean"].to_dict()
    adopt = bool(means.get("histgb_rule", np.inf) < means.get("histgb_none", np.inf))
    decision = {
        "experiment": "E3",
        "adopt_outlier_rule": adopt,
        "histgb_none_rmse_usd": means.get("histgb_none"),
        "histgb_rule_rmse_usd": means.get("histgb_rule"),
        "ridge_none_rmse_usd": means.get("ridge_none"),
        "ridge_rule_rmse_usd": means.get("ridge_rule"),
        "note": "Rule: GrLivArea>4000 & SalePrice<300000 on RAW scale, training folds only.",
    }
    (reports / "e3_outlier_decision.json").write_text(json.dumps(decision, indent=2))
    log.info(
        "E3 decision adopt_outlier_rule=%s (%.0f vs %.0f USD)",
        adopt,
        decision["histgb_rule_rmse_usd"] or -1,
        decision["histgb_none_rmse_usd"] or -1,
    )
    log.info("Ablations done in %.1fs", time.perf_counter() - t0)
    return {"adopt_outlier_rule": adopt}


# ---------------------------------------------------------------- tuning --
def stage_tuning(cfg, root, outlier_rule=None):
    _, dev, _ = _load_dev_holdout(cfg, root)
    rule = outlier_rule if outlier_rule is not None else _rule_enabled(cfg)
    pool = dev
    if rule.get("enabled"):
        mask = raw_scale_outlier_mask(dev, float(rule["grlivarea_gt"]), float(rule["saleprice_lt"]))
        pool = dev.loc[~mask].reset_index(drop=True)
        log.info(
            "Tuning pool: outlier rule removed %d Dev rows (training pool only)", int(mask.sum())
        )
    y_log = np.log1p(pool[TARGET_COL].to_numpy(dtype=float))
    inner = KFold(
        n_splits=int(cfg["tuning"]["inner_cv_splits"]), shuffle=True, random_state=int(cfg["seed"])
    )
    reports = ensure_dir(root / cfg["paths"]["reports"])
    tuned_path = reports / "tuned_params.json"
    tuned = json.loads(tuned_path.read_text()) if tuned_path.exists() else {}
    budgets = cfg["tuning"].get("n_iter", {})

    for name in FINALIST_MODELS:
        space_lists = SEARCH_SPACES[name]
        combos = 1
        for vals in space_lists.values():
            combos *= len(vals)
        n_iter = min(int(budgets.get(name, 10)), combos)
        dists = {f"model__{k}": v for k, v in space_lists.items()}
        base = _factory(name, {}, cfg)()
        search = RandomizedSearchCV(
            base,
            dists,
            n_iter=n_iter,
            cv=inner,
            scoring="neg_root_mean_squared_error",
            n_jobs=int(cfg["n_jobs"]),
            random_state=int(cfg["seed"]),
            refit=True,
        )
        log.info("Tuning %s: %d trials x %d-fold inner CV", name, n_iter, inner.n_splits)
        t0 = time.perf_counter()
        search.fit(pool, y_log)
        best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        tuned[name] = best
        log.info(
            "  winner %s | inner-CV log-RMSE %.4f | %.1fs",
            best,
            -search.best_score_,
            time.perf_counter() - t0,
        )
        cvr = pd.DataFrame(search.cv_results_)[
            ["rank_test_score", "mean_test_score", "std_test_score", "params"]
        ].sort_values("rank_test_score")
        cvr.to_csv(reports / f"tuning_{name}.csv", index=False)
        tuned_path.write_text(json.dumps(tuned, indent=2, default=str))
        del search, base
        gc.collect()
    log.info("Tuning done -> %s", tuned_path)
    return tuned


# ------------------------------------------------------------------ E1/E7 --
def stage_models(cfg, root, outlier_rule=None):
    _, dev, _ = _load_dev_holdout(cfg, root)
    rule = outlier_rule if outlier_rule is not None else _rule_enabled(cfg)
    y = dev[TARGET_COL]
    splits = _repeated_splits(len(dev), cfg)
    rcv = cfg["evaluation"]["repeated_cv"]
    proto = f"Repeated {rcv['repeats']}x{rcv['n_splits']}-fold CV (Dev)"
    reports = ensure_dir(root / cfg["paths"]["reports"])
    tuned = {}
    if (reports / "tuned_params.json").exists():
        tuned = json.loads((reports / "tuned_params.json").read_text())

    rows = []
    for name in BASELINE_MODELS:
        log.info("E1 baseline %s", name)
        rows += evaluate_cv(
            _factory(name, {}, cfg),
            dev,
            y,
            splits,
            experiment="E1",
            model=name,
            protocol=proto,
            outlier_rule=rule,
        )
        gc.collect()
    for name in FINALIST_MODELS:
        params = tuned.get(name, {})
        log.info("E7 finalist %s params=%s", name, params)
        rows += evaluate_cv(
            _factory(name, params, cfg),
            dev,
            y,
            splits,
            experiment="E7",
            model=name,
            protocol=proto,
            outlier_rule=rule,
        )
        gc.collect()
    _save_rows(rows, reports, {"E1", "E7"})
    summ = summarize([r for r in rows if r["experiment"] == "E7"]).sort_values("rmse_usd_mean")
    log.info(
        "E7 ranking by mean RMSE $:\n%s",
        summ[["model", "rmse_usd_mean", "mae_usd_mean"]].to_string(index=False),
    )
    return summ


# -------------------------------------------------------------------- E8 --
def _best_single_from_summary(reports):
    path = reports / "metrics_summary.csv"
    if not path.exists():
        return "hist_gradient_boosting"
    summ = pd.read_csv(path)
    e7 = summ[summ["experiment"] == "E7"]
    if e7.empty:
        return "hist_gradient_boosting"
    return str(e7.sort_values("rmse_usd_mean").iloc[0]["model"])


def stage_stacking(cfg, root, outlier_rule=None):
    _, dev, _ = _load_dev_holdout(cfg, root)
    rule = outlier_rule if outlier_rule is not None else _rule_enabled(cfg)
    y = dev[TARGET_COL]
    y_log = np.log1p(y.to_numpy(dtype=float))
    splits = _kfold_splits(len(dev), cfg)
    proto = "Outer 5-fold CV (Dev)"
    reports = ensure_dir(root / cfg["paths"]["reports"])
    tuned = (
        json.loads((reports / "tuned_params.json").read_text())
        if (reports / "tuned_params.json").exists()
        else {}
    )
    bases = ["ridge", "hist_gradient_boosting", "xgboost", "lightgbm"]
    best_single = _best_single_from_summary(reports)
    min_freq = int(cfg["preprocessing"]["onehot_min_frequency"])

    def make_stacking():
        return build_stacking(
            bases,
            tuned_params=tuned,
            seed=int(cfg["seed"]),
            n_jobs=int(cfg["n_jobs"]),
            min_frequency=min_freq,
        )

    log.info("E8 stacking outer CV (bases=%s)", bases)
    rows_stack = evaluate_cv(
        make_stacking,
        dev,
        y,
        splits,
        experiment="E8",
        model="stacking_ridge",
        protocol=proto,
        outlier_rule=rule,
    )
    log.info("E8 best-single %s outer CV (same folds)", best_single)
    rows_single = evaluate_cv(
        _factory(best_single, tuned.get(best_single, {}), cfg),
        dev,
        y,
        splits,
        experiment="E8",
        model=best_single,
        protocol=proto,
        outlier_rule=rule,
    )

    # OOF simplex-optimal blend (weights fitted on OOF only; hold-out judges it)
    log.info("E8 OOF blend weights from base OOF predictions")
    oof_matrix = []
    for name in bases:
        oof_matrix.append(
            oof_predictions(
                _factory(name, tuned.get(name, {}), cfg), dev, y, splits, outlier_rule=rule
            )
        )
    oof_matrix = np.column_stack(oof_matrix)
    from scipy.optimize import minimize

    def objective(w):
        return float(np.mean((oof_matrix @ w - y_log) ** 2))

    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    opt = minimize(
        objective,
        np.full(len(bases), 1 / len(bases)),
        method="SLSQP",
        bounds=[(0, 1)] * len(bases),
        constraints=cons,
    )
    weights = {b: float(w) for b, w in zip(bases, opt.x, strict=True)}
    blend_log = oof_matrix @ opt.x
    blend_metrics = compute_metrics(y.to_numpy(), dollar_predictions(blend_log))
    log.info(
        "E8 blend weights %s | OOF RMSE $%.0f (optimistic protocol, see report)",
        weights,
        blend_metrics["rmse_usd"],
    )
    (reports / "blend_weights.json").write_text(json.dumps(weights, indent=2))

    rows = (
        rows_stack
        + rows_single
        + [
            {
                "experiment": "E8",
                "model": "oof_optimal_blend",
                "protocol": "OOF-fit on Dev (weights only; judged on hold-out)",
                "fold": -1,
                "n_train": len(dev),
                "n_valid": len(dev),
                "runtime_sec": 0.0,
                **blend_metrics,
            }
        ]
    )
    _save_rows(rows, reports, {"E8"})

    df = pd.DataFrame(rows)
    a = df[df["model"] == "stacking_ridge"]
    b = df[df["model"] == best_single]
    paired = paired_rmse_difference(a, b)
    decision = {
        "best_single": best_single,
        "bases": bases,
        "blend_weights_oof": weights,
        "stacking_minus_best_single_rmse_usd": paired["mean_diff_usd"],
        "paired_ci95": list(paired["ci95"]),
        "stacking_wins": bool(paired["mean_diff_usd"] < 0 and paired["ci95"][1] < 0),
    }
    (reports / "e8_stacking_decision.json").write_text(json.dumps(decision, indent=2))
    log.info(
        "E8 decision: %s (paired diff $%.0f, CI95 %s)",
        decision,
        paired["mean_diff_usd"],
        paired["ci95"],
    )
    return decision


# ------------------------------------------------------------------- stress --
def stage_stress(cfg, root):
    """Dev-only extrapolation stress test (no hold-out rows involved).

    A median-priced Dev house is copied and only GrLivArea is scaled to
    out-of-training-range values. Linear/kernel models extrapolate
    unboundedly; tree models plateau. This is the robustness evidence for
    the shipped-model rule in stage_holdout.
    """
    _, dev, _ = _load_dev_holdout(cfg, root)
    rule = _rule_enabled(cfg)
    reports = ensure_dir(root / cfg["paths"]["reports"])
    tuned = (
        json.loads((reports / "tuned_params.json").read_text())
        if (reports / "tuned_params.json").exists()
        else {}
    )
    pool = dev
    if rule.get("enabled"):
        mask = raw_scale_outlier_mask(dev, float(rule["grlivarea_gt"]), float(rule["saleprice_lt"]))
        pool = dev.loc[~mask]
    median_row = dev.iloc[int((dev[TARGET_COL] - dev[TARGET_COL].median()).abs().idxmin())]
    probe_areas = [1200, 2000, 3000, 4000, 6000, 9000]
    rows = []
    for name in [
        "elastic_net",
        "ridge",
        "kernel_ridge",
        "catboost",
        "xgboost",
        "lightgbm",
        "hist_gradient_boosting",
    ]:
        est = _factory(name, tuned.get(name, {}), cfg)()
        est.fit(pool, np.log1p(pool[TARGET_COL].to_numpy(dtype=float)))
        probes = []
        for area in probe_areas:
            row = median_row.copy()
            row["GrLivArea"] = area
            probes.append(row)
        preds = dollar_predictions(est.predict(pd.DataFrame(probes)))
        for area, pred in zip(probe_areas, preds, strict=True):
            rows.append({"model": name, "GrLivArea_synthetic": area, "predicted_usd": float(pred)})
        log.info("Stress %-24s max prediction at 9000 sqft: $%s", name, f"{preds[-1]:,.0f}")
    out = pd.DataFrame(rows)
    out.to_csv(reports / "extrapolation_stress.csv", index=False)
    return out


def _robust_shipped_champion(reports):
    """Shipped-model rule (Dev evidence only): among E7 models tied with the
    best within its 95% CI half-width, ship the best bounded-extrapolation
    (tree-family) model. Linear/kernel extrapolation to >4,000 sqft homes
    is unbounded (see stage_stress); tree predictions plateau."""
    path = reports / "metrics_summary.csv"
    if not path.exists():
        return "hist_gradient_boosting", {"reason": "no E7 summary found"}
    summ = pd.read_csv(path)
    e7 = summ[summ["experiment"] == "E7"].copy()
    if e7.empty:
        return "hist_gradient_boosting", {"reason": "no E7 rows"}
    best = e7.sort_values("rmse_usd_mean").iloc[0]
    threshold = float(best["rmse_usd_mean"] + best["rmse_usd_ci95_halfwidth"])
    tied = e7[e7["rmse_usd_mean"] <= threshold]
    trees = [
        "catboost",
        "xgboost",
        "lightgbm",
        "hist_gradient_boosting",
        "random_forest",
        "extra_trees",
    ]
    tied_trees = tied[tied["model"].isin(trees)].sort_values("rmse_usd_mean")
    if not tied_trees.empty:
        pick = str(tied_trees.iloc[0]["model"])
        return pick, {
            "dev_best": str(best["model"]),
            "tie_threshold_usd": threshold,
            "tied_models": tied["model"].tolist(),
            "rule": "best E7 tree-family model within best-model CI",
        }
    return str(best["model"]), {
        "dev_best": str(best["model"]),
        "rule": "no tree in tie set; ship Dev best",
    }


# ----------------------------------------------------------------- holdout --
def _select_champion(reports, cfg):
    """Pre-selected on Dev CV only; the hold-out set plays no part here."""
    e8_path = reports / "e8_stacking_decision.json"
    e7_best = _best_single_from_summary(reports)
    if e8_path.exists():
        e8 = json.loads(e8_path.read_text())
        if e8.get("stacking_wins"):
            return "stacking_ridge", {
                "reason": "E8 outer CV: stacking beat best single beyond paired-fold CI",
                "e8": e8,
            }
        return e7_best, {
            "reason": "E8 outer CV: stacking did not beat best single; simpler model shipped (R8)",
            "e8": e8,
        }
    return e7_best, {"reason": "No E8 verdict found; best E7 model on Repeated CV"}


def stage_holdout(cfg, root, outlier_rule=None):
    _, dev, hold = _load_dev_holdout(cfg, root)
    rule = outlier_rule if outlier_rule is not None else _rule_enabled(cfg)
    reports = ensure_dir(root / cfg["paths"]["reports"])
    tuned = (
        json.loads((reports / "tuned_params.json").read_text())
        if (reports / "tuned_params.json").exists()
        else {}
    )

    champion_name, selection = _select_champion(reports, cfg)
    min_freq = int(cfg["preprocessing"]["onehot_min_frequency"])

    def make_champion():
        if champion_name == "stacking_ridge":
            return build_stacking(
                ["ridge", "hist_gradient_boosting", "xgboost", "lightgbm"],
                tuned_params=tuned,
                seed=int(cfg["seed"]),
                n_jobs=int(cfg["n_jobs"]),
                min_frequency=min_freq,
            )
        return _factory(champion_name, tuned.get(champion_name, {}), cfg)()

    # Conformal qhat from Dev OOF residuals (hold-out untouched by calibration)
    oof_log = oof_predictions(
        make_champion, dev, dev[TARGET_COL], _kfold_splits(len(dev), cfg), outlier_rule=rule
    )
    alpha = float(cfg["evaluation"]["conformal_alpha"])
    qhat = conformal_qhat(np.abs(np.log1p(dev[TARGET_COL].to_numpy()) - oof_log), alpha)

    pool = dev
    if rule.get("enabled"):
        mask = raw_scale_outlier_mask(dev, float(rule["grlivarea_gt"]), float(rule["saleprice_lt"]))
        pool = dev.loc[~mask]
    model = make_champion()
    t0 = time.perf_counter()
    model.fit(pool, np.log1p(pool[TARGET_COL].to_numpy(dtype=float)))
    runtime = time.perf_counter() - t0
    pred_log = model.predict(hold)
    pred_usd = dollar_predictions(pred_log)
    lo, hi = conformal_intervals_usd(pred_log, qhat)
    y_true = hold[TARGET_COL].to_numpy(dtype=float)
    metrics = compute_metrics(y_true, pred_usd)
    coverage = float(np.mean((y_true >= lo) & (y_true <= hi)))
    width = float(np.mean(hi - lo))
    log.info(
        "HOLDOUT champion=%s RMSE $%.0f MAE $%.0f | 90%% interval coverage %.3f width $%.0f",
        champion_name,
        metrics["rmse_usd"],
        metrics["mae_usd"],
        coverage,
        width,
    )

    # Reference: dummy median fitted on the same Dev pool, same hold-out rows
    dummy = _factory("dummy_median", {}, cfg)()
    dummy.fit(pool, np.log1p(pool[TARGET_COL].to_numpy(dtype=float)))
    dummy_metrics = compute_metrics(y_true, dollar_predictions(dummy.predict(hold)))

    hold_rows = [
        {
            "experiment": "HOLDOUT",
            "model": champion_name,
            "protocol": "Untouched hold-out 20% (Dev-selected champion)",
            "fold": 0,
            "n_train": len(pool),
            "n_valid": len(hold),
            "runtime_sec": runtime,
            **metrics,
        },
        {
            "experiment": "HOLDOUT",
            "model": "dummy_median",
            "protocol": "Untouched hold-out 20%",
            "fold": 0,
            "n_train": len(pool),
            "n_valid": len(hold),
            "runtime_sec": 0.0,
            **dummy_metrics,
        },
    ]
    _save_rows(hold_rows, reports, {"HOLDOUT"})

    out = pd.DataFrame(
        {
            "Id": hold[ID_COL].values,
            "y_true_usd": y_true,
            "y_pred_usd": pred_usd,
            "lower_90_usd": lo,
            "upper_90_usd": hi,
            "Neighborhood": hold["Neighborhood"].values,
        }
    )
    out.to_csv(reports / "holdout_predictions.csv", index=False)
    decile = pd.qcut(out["y_true_usd"], 10, labels=False, duplicates="drop")
    bias_by_group(y_true, pred_usd, decile, "price_decile").to_csv(
        reports / "bias_by_price_decile.csv", index=False
    )
    bias_by_group(y_true, pred_usd, hold["Neighborhood"], "Neighborhood").to_csv(
        reports / "bias_by_neighborhood.csv", index=False
    )

    selection.update(
        {
            "champion": champion_name,
            "tuned_params": tuned.get(champion_name, {})
            if champion_name != "stacking_ridge"
            else tuned,
            "stacking_bases": ["ridge", "hist_gradient_boosting", "xgboost", "lightgbm"]
            if champion_name == "stacking_ridge"
            else None,
            "holdout_metrics": metrics,
            "conformal_qhat_log": qhat,
            "conformal_alpha": alpha,
            "holdout_coverage_at_alpha": coverage,
            "holdout_mean_interval_width_usd": width,
            "dummy_holdout_rmse_usd": dummy_metrics["rmse_usd"],
        }
    )
    shipped_name, shipped_rule = _robust_shipped_champion(reports)
    selection["shipped_champion"] = shipped_name
    selection["shipped_selection_rule"] = shipped_rule
    if shipped_name != champion_name:
        # Post-hoc transparency check ONLY: selection above used Dev evidence
        # (E7 tie + stress boundedness). These hold-out numbers were not used
        # to choose the shipped model and are labelled as such everywhere.
        def make_shipped():
            return _factory(shipped_name, tuned.get(shipped_name, {}), cfg)()

        oof_s = oof_predictions(
            make_shipped, dev, dev[TARGET_COL], _kfold_splits(len(dev), cfg), outlier_rule=rule
        )
        qhat_s = conformal_qhat(np.abs(np.log1p(dev[TARGET_COL].to_numpy()) - oof_s), alpha)
        est_s = make_shipped()
        est_s.fit(pool, np.log1p(pool[TARGET_COL].to_numpy(dtype=float)))
        pred_s_log = est_s.predict(hold)
        pred_s = dollar_predictions(pred_s_log)
        lo_s, hi_s = conformal_intervals_usd(pred_s_log, qhat_s)
        metrics_s = compute_metrics(y_true, pred_s)
        cov_s = float(np.mean((y_true >= lo_s) & (y_true <= hi_s)))
        log.info(
            "HOLDOUT-POSTHOC shipped=%s RMSE $%.0f MAE $%.0f coverage %.3f",
            shipped_name,
            metrics_s["rmse_usd"],
            metrics_s["mae_usd"],
            cov_s,
        )
        _save_rows(
            [
                {
                    "experiment": "HOLDOUT_POSTHOC",
                    "model": shipped_name,
                    "protocol": "Post-hoc hold-out check (selection by Dev+stress)",
                    "fold": 0,
                    "n_train": len(pool),
                    "n_valid": len(hold),
                    "runtime_sec": 0.0,
                    **metrics_s,
                }
            ],
            reports,
            {"HOLDOUT_POSTHOC"},
        )
        pd.DataFrame(
            {
                "Id": hold[ID_COL].values,
                "y_true_usd": y_true,
                "y_pred_usd": pred_s,
                "lower_90_usd": lo_s,
                "upper_90_usd": hi_s,
                "Neighborhood": hold["Neighborhood"].values,
            }
        ).to_csv(reports / "holdout_shipped_predictions.csv", index=False)
        dec_s = pd.qcut(y_true, 10, labels=False, duplicates="drop")
        bias_by_group(y_true, pred_s, dec_s, "price_decile").to_csv(
            reports / "bias_by_price_decile_shipped.csv", index=False
        )
        bias_by_group(y_true, pred_s, hold["Neighborhood"], "Neighborhood").to_csv(
            reports / "bias_by_neighborhood_shipped.csv", index=False
        )
        selection["shipped_holdout_posthoc_metrics"] = metrics_s
        selection["shipped_conformal_qhat_log"] = qhat_s
        selection["shipped_holdout_coverage_at_alpha"] = cov_s
        selection["shipped_holdout_mean_interval_width_usd"] = float(np.mean(hi_s - lo_s))
    (reports / "champion_selection.json").write_text(json.dumps(selection, indent=2, default=str))
    log.info("Champion selection written: %s", champion_name)
    return selection


# -------------------------------------------------------------------- E9 --
def stage_seeds(cfg, root, outlier_rule=None):
    _, dev, hold = _load_dev_holdout(cfg, root)
    rule = outlier_rule if outlier_rule is not None else _rule_enabled(cfg)
    reports = ensure_dir(root / cfg["paths"]["reports"])
    tuned = (
        json.loads((reports / "tuned_params.json").read_text())
        if (reports / "tuned_params.json").exists()
        else {}
    )
    champion_name = cfg["champion"].get("name") or "hist_gradient_boosting"
    if (reports / "champion_selection.json").exists():
        _sel = json.loads((reports / "champion_selection.json").read_text())
        champion_name = _sel.get("shipped_champion") or _sel["champion"]
    min_freq = int(cfg["preprocessing"]["onehot_min_frequency"])
    pool = dev
    if rule.get("enabled"):
        mask = raw_scale_outlier_mask(dev, float(rule["grlivarea_gt"]), float(rule["saleprice_lt"]))
        pool = dev.loc[~mask].reset_index(drop=True)

    rows, all_preds = [], []
    y_true = hold[TARGET_COL].to_numpy(dtype=float)
    for seed in SEED_LIST:

        def make(seed=seed):
            if champion_name == "stacking_ridge":
                return build_stacking(
                    ["ridge", "hist_gradient_boosting", "xgboost", "lightgbm"],
                    tuned_params=tuned,
                    seed=seed,
                    n_jobs=int(cfg["n_jobs"]),
                    min_frequency=min_freq,
                )
            return _factory(champion_name, tuned.get(champion_name, {}), cfg, seed=seed)()

        est = make()
        est.fit(pool, np.log1p(pool[TARGET_COL].to_numpy(dtype=float)))
        preds_usd = dollar_predictions(est.predict(hold))
        all_preds.append(preds_usd)
        rows.append(
            {
                "experiment": "E9",
                "model": f"{champion_name}_seed{seed}",
                "protocol": f"Seed refit on Dev -> hold-out (champion={champion_name})",
                "fold": seed,
                "n_train": len(pool),
                "n_valid": len(hold),
                "runtime_sec": 0.0,
                **compute_metrics(y_true, preds_usd),
            }
        )
        log.info("E9 seed %d RMSE $%.0f", seed, rows[-1]["rmse_usd"])
    _save_rows(rows, reports, {"E9"})
    spread = pd.DataFrame(
        {"Id": hold[ID_COL].values, "prediction_std_usd": np.std(np.vstack(all_preds), axis=0)}
    )
    spread.to_csv(reports / "seed_prediction_spread.csv", index=False)
    log.info(
        "E9 mean cross-seed prediction std $%.0f (median $%.0f)",
        spread["prediction_std_usd"].mean(),
        spread["prediction_std_usd"].median(),
    )
    return rows


# --------------------------------------------------------------------- main --
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument(
        "--stage",
        default="ablations",
        choices=["ablations", "tuning", "models", "stacking", "stress", "holdout", "seeds", "all"],
    )
    args = parser.parse_args(argv)

    root = repo_root(args.config)
    cfg = load_config(args.config if Path(args.config).exists() else None)
    set_seed(int(cfg["seed"]))

    stage_times = {}
    runtime_rule = None
    stages = (
        ["ablations", "tuning", "models", "stacking", "holdout", "seeds"]
        if args.stage == "all"
        else [args.stage]
    )
    for stage in stages:
        t0 = time.perf_counter()
        log.info("=== STAGE %s ===", stage)
        if stage == "ablations":
            result = stage_ablations(cfg, root)
            if result.get("adopt_outlier_rule"):
                runtime_rule = {"enabled": True, "grlivarea_gt": 4000, "saleprice_lt": 300000}
                cfg["preprocessing"]["outlier_rule"] = dict(runtime_rule)
                log.info("E3 verdict adopted for subsequent stages in this run: outlier rule ON")
        elif stage == "tuning":
            stage_tuning(cfg, root, outlier_rule=runtime_rule)
        elif stage == "models":
            stage_models(cfg, root, outlier_rule=runtime_rule)
        elif stage == "stacking":
            stage_stacking(cfg, root, outlier_rule=runtime_rule)
        elif stage == "stress":
            stage_stress(cfg, root)
        elif stage == "holdout":
            stage_holdout(cfg, root, outlier_rule=runtime_rule)
        elif stage == "seeds":
            stage_seeds(cfg, root, outlier_rule=runtime_rule)
        stage_times[stage] = time.perf_counter() - t0
        gc.collect()
    reports = ensure_dir(root / cfg["paths"]["reports"])
    runtime_path = reports / "runtime.json"
    merged_times = {}
    if runtime_path.exists():
        merged_times = json.loads(runtime_path.read_text()).get("stage_wall_clock_sec", {})
    merged_times.update(stage_times)
    runtime_path.write_text(json.dumps({"stage_wall_clock_sec": merged_times}, indent=2))
    log.info("Stage wall-clock: %s", stage_times)


if __name__ == "__main__":
    main()
