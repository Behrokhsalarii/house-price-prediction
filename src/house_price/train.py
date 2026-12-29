"""Final training CLI: fit the selected champion on ALL labelled data.

    python -m house_price.train --config config/default.yaml
    python -m house_price.train --config config/default.yaml --quick   # smoke run

The champion (name + tuned params) is frozen in config by
``experiments.py`` — this module never re-selects a model using test or
hold-out data. It serialises the ENTIRE pipeline (preprocessing + model)
plus the conformal quantile into ``artifacts/model.joblib`` and records
data hash, config, versions and runtime in ``artifacts/metadata.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from ._factory import make_champion_pipeline
from .config import load_config, repo_root
from .constants import ID_COL, TARGET_COL
from .data import check_official_fingerprint, load_csv, raw_scale_outlier_mask
from .evaluate import compute_metrics, conformal_qhat, dollar_predictions, oof_predictions
from .predict import write_submission
from .utils import ensure_dir, get_logger, package_versions, set_seed

log = get_logger(__name__)


def _fit_indices(df: pd.DataFrame, outlier_rule: dict) -> np.ndarray:
    idx = np.arange(len(df))
    if outlier_rule.get("enabled"):
        mask = raw_scale_outlier_mask(
            df, float(outlier_rule["grlivarea_gt"]), float(outlier_rule["saleprice_lt"])
        ).to_numpy()
        removed = df.loc[mask, ID_COL].tolist()
        log.info("Outlier rule removed %d training rows (Ids %s)", mask.sum(), removed)
        return idx[~mask]
    return idx


def train(
    config: dict,
    *,
    quick: bool = False,
    train_path: str | Path,
    test_path: str | Path | None,
    out_dir: str | Path,
) -> dict:
    start = time.perf_counter()
    seed, n_jobs = int(config["seed"]), int(config["n_jobs"])
    set_seed(seed)
    out_dir = ensure_dir(out_dir)

    df = load_csv(train_path, is_train=True)
    fingerprint = check_official_fingerprint(train_path, is_train=True)
    if quick:
        df = (
            df.sample(n=min(400, len(df)), random_state=seed)
            .sort_values(ID_COL)
            .reset_index(drop=True)
        )
        log.warning(
            "QUICK mode: training on a %d-row subsample (artifact is not for delivery)", len(df)
        )

    champion_cfg = config["champion"]
    name = champion_cfg.get("name") or "hist_gradient_boosting"
    params = champion_cfg.get("params") or {}
    min_freq = int(config["preprocessing"]["onehot_min_frequency"])
    rule = config["preprocessing"]["outlier_rule"]

    def make():
        return make_champion_pipeline(
            name, params, seed=seed, n_jobs=n_jobs, min_frequency=min_freq
        )

    # Conformal quantile from 5-fold OOF residuals on the full training set.
    n_splits = 3 if quick else 5
    splits = list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(df))
    oof_log = oof_predictions(make, df, df[TARGET_COL], splits)
    alpha = float(config["evaluation"]["conformal_alpha"])
    qhat = conformal_qhat(np.abs(np.log1p(df[TARGET_COL].to_numpy()) - oof_log), alpha)
    oof_metrics = compute_metrics(df[TARGET_COL].to_numpy(), dollar_predictions(oof_log))
    log.info(
        "OOF (5-fold, full train) RMSE $%.0f | conformal qhat(log)=%.4f",
        oof_metrics["rmse_usd"],
        qhat,
    )

    fit_idx = _fit_indices(df, rule)
    X_fit = df.iloc[fit_idx]
    model = make()
    model.fit(X_fit, np.log1p(X_fit[TARGET_COL].to_numpy(dtype=float)))
    log.info("Fitted champion %r on %d rows", name, len(X_fit))

    bundle = {
        "model": model,
        "conformal_qhat_log": qhat,
        "conformal_alpha": alpha,
        "champion": name,
        "target_transform": "log1p",
        "trained_row_count": int(len(X_fit)),
    }
    joblib.dump(bundle, out_dir / "model.joblib")

    metadata = {
        "champion": name,
        "champion_params": params,
        "seed": seed,
        "n_jobs": n_jobs,
        "data_fingerprint": fingerprint,
        "quick_mode": quick,
        "oof_full_train_metrics": oof_metrics,
        "conformal_qhat_log": qhat,
        "conformal_alpha": alpha,
        "versions": package_versions(),
        "runtime_sec": time.perf_counter() - start,
        "outlier_rule": rule,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    pd.DataFrame(
        {"Id": df[ID_COL], "SalePrice": df[TARGET_COL], "oof_pred_usd": dollar_predictions(oof_log)}
    ).to_csv(out_dir / "oof_predictions.csv", index=False)

    if test_path is not None and Path(test_path).exists():
        test_df = load_csv(test_path, is_train=False)
        write_submission(bundle, test_df, out_dir / "submission.csv")
    else:
        log.warning("No test CSV at %s; submission skipped (train succeeded)", test_path)
    log.info("Done in %.1fs -> %s", metadata["runtime_sec"], out_dir / "model.joblib")
    return metadata


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--train", default=None)
    parser.add_argument("--test", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--quick", action="store_true", help="400-row smoke run, 3-fold conformal")
    args = parser.parse_args(argv)

    root = repo_root(args.config)
    config = load_config(args.config if Path(args.config).exists() else None)
    train_path = Path(args.train) if args.train else root / config["paths"]["train"]
    test_path = Path(args.test) if args.test else root / config["paths"]["test"]
    out_dir = Path(args.output_dir) if args.output_dir else root / config["paths"]["artifacts"]
    train(config, quick=args.quick, train_path=train_path, test_path=test_path, out_dir=out_dir)


if __name__ == "__main__":
    main()
