"""Prediction CLI: load the bundled artifact, validate schema, never emit NaN.

    python -m house_price.predict --model artifacts/model.joblib \
        --input data/test.csv --output submission.csv            # Kaggle format
    python -m house_price.predict --model artifacts/model.joblib \
        --input house.json                                       # point + 90% interval

Robustness (rule R7): unseen categories, all-NaN groups and extreme numerics
produce finite prices >= 0; schema problems raise actionable errors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .constants import FEATURE_COLUMNS, ID_COL
from .data import validate_dataframe
from .evaluate import conformal_intervals_usd, dollar_predictions
from .utils import get_logger

log = get_logger(__name__)


def load_bundle(path: str | Path) -> dict:
    bundle = joblib.load(path)  # noqa: S301 - artifact produced by our own train.py
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"{path} is not a house_price model bundle (expected dict with 'model')")
    return bundle


def predict_dataframe(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Return Id (input order preserved) + point price + conformal interval when available."""
    missing_cols = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Input is missing required feature columns: {missing_cols}")
    if ID_COL not in df:
        raise ValueError(f"Input is missing required column {ID_COL!r}")
    if df[ID_COL].duplicated().any():
        raise ValueError("Input contains duplicate Id values; refusing to guess row identities")

    X = df.copy()
    pred_log = np.asarray(bundle["model"].predict(X), dtype=float)
    if not np.isfinite(pred_log).all():
        raise ValueError("Model produced non-finite predictions; refusing to write output")
    point = dollar_predictions(pred_log)

    out = pd.DataFrame({ID_COL: df[ID_COL].values, "SalePrice": point})
    qhat = bundle.get("conformal_qhat_log")
    if qhat is not None:
        lo, hi = conformal_intervals_usd(pred_log, float(qhat))
        out["SalePrice_lower"] = lo
        out["SalePrice_upper"] = hi
    if out[["SalePrice"]].isna().any().any() or (out["SalePrice"] < 0).any():
        raise ValueError("Prediction failed the finite/>=0 output contract")
    return out


def write_submission(bundle: dict, test_df: pd.DataFrame, output: str | Path) -> Path:
    preds = predict_dataframe(bundle, test_df)
    submission = preds[[ID_COL, "SalePrice"]].copy()
    assert (submission[ID_COL].values == test_df[ID_COL].values).all(), "Id order changed!"
    submission.to_csv(output, index=False)
    log.info("Wrote %s rows to %s", len(submission), output)
    return Path(output)


def _read_input(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text())
        rows = payload if isinstance(payload, list) else [payload]
        return pd.DataFrame(rows)
    return pd.read_csv(path)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="artifacts/model.joblib")
    parser.add_argument("--input", required=True, help="CSV/JSON with Id + all feature columns")
    parser.add_argument(
        "--output", default=None, help="Output CSV (default: submission.csv for CSV input)"
    )
    parser.add_argument(
        "--with-intervals", action="store_true", help="Include lower/upper columns in output"
    )
    args = parser.parse_args(argv)

    bundle = load_bundle(args.model)
    df = _read_input(Path(args.input))
    is_submission_input = "SalePrice" not in df.columns
    if not is_submission_input:  # labelled rows still validate as train-shaped input
        validate_dataframe(df, is_train=True, source=args.input)
    preds = predict_dataframe(bundle, df)

    if args.output:
        cols = list(preds.columns) if args.with_intervals else [ID_COL, "SalePrice"]
        preds[cols].to_csv(args.output, index=False)
        log.info("Wrote %s", args.output)
    else:
        print(preds.to_string(index=False))


if __name__ == "__main__":
    main()
