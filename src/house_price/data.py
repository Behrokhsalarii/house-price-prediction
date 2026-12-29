"""Data loading, contract validation, frozen splits and download fallback.

Contract (checked loudly, never silently): expected columns, unique ``Id``,
``SalePrice > 0`` on labelled data, and - for the official Kaggle files -
the pinned shapes/hashes from ``constants.py``.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from .constants import (
    EXPECTED_TEST_SHA256,
    EXPECTED_TEST_SHAPE,
    EXPECTED_TRAIN_SHA256,
    EXPECTED_TRAIN_SHAPE,
    FEATURE_COLUMNS,
    ID_COL,
    MIRROR_BASE_URL,
    OFFICIAL_DATA_URL,
    TARGET_COL,
)
from .utils import get_logger, sha256_file

log = get_logger(__name__)


def raw_scale_outlier_mask(
    df: pd.DataFrame,
    grlivarea_gt: float = 4000,
    saleprice_lt: float = 300_000,
) -> pd.Series:
    """Training-pool cleaning rule on the RAW dollar scale.

    Removes houses with ``GrLivArea > grlivarea_gt`` sold below
    ``saleprice_lt`` dollars (the two famous suspicious Ames rows, Ids 524
    and 1299). On the log1p target scale the identical rule is
    ``log1p(SalePrice) < log1p(saleprice_lt) ~= 12.6115``; comparing a
    log-scale target against 300000 (the original notebook's bug, F-02)
    would be always-True. This mask is only ever applied to *training*
    rows; validation/test rows are never filtered.
    """
    return (df["GrLivArea"] > grlivarea_gt) & (df[TARGET_COL] < saleprice_lt)


def validate_dataframe(df: pd.DataFrame, *, is_train: bool, source: str = "<dataframe>") -> None:
    expected = set(FEATURE_COLUMNS) | {ID_COL} | ({TARGET_COL} if is_train else set())
    actual = set(df.columns)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        raise ValueError(f"{source}: missing required columns: {missing}")
    if extra:
        raise ValueError(f"{source}: unexpected columns: {extra}")
    if df[ID_COL].duplicated().any():
        raise ValueError(f"{source}: duplicate {ID_COL} values found")
    if not pd.api.types.is_numeric_dtype(df[ID_COL]):
        raise ValueError(f"{source}: {ID_COL} must be numeric")
    if is_train:
        prices = pd.to_numeric(df[TARGET_COL], errors="coerce")
        if prices.isna().any() or (prices <= 0).any():
            raise ValueError(f"{source}: {TARGET_COL} must be present and > 0 on every train row")


def load_csv(path: str | Path, *, is_train: bool) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the official Kaggle files from "
            f"{OFFICIAL_DATA_URL} (or run scripts/download_data.py) and place "
            f"them at data/train.csv and data/test.csv."
        )
    df = pd.read_csv(path)
    validate_dataframe(df, is_train=is_train, source=str(path))
    return df


def check_official_fingerprint(path: str | Path, *, is_train: bool) -> dict:
    """Verify shape + SHA-256 against the pinned official Kaggle files."""
    shape_expected = EXPECTED_TRAIN_SHAPE if is_train else EXPECTED_TEST_SHAPE
    hash_expected = EXPECTED_TRAIN_SHA256 if is_train else EXPECTED_TEST_SHA256
    df = pd.read_csv(path, usecols=[ID_COL])
    digest = sha256_file(path)
    info = {
        "path": str(path),
        "sha256": digest,
        "rows": int(len(df)),
        "hash_matches_official": digest == hash_expected,
        "shape_matches_official": (len(df), len(pd.read_csv(path, nrows=0).columns))
        == shape_expected,
    }
    if not info["hash_matches_official"]:
        log.warning(
            "%s hash %s differs from pinned official Kaggle hash %s "
            "(acceptable only if you re-downloaded the data yourself)",
            path,
            digest[:12],
            hash_expected[:12],
        )
    return info


def frozen_dev_holdout_split(
    y: pd.Series, holdout_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """One frozen, price-stratified hold-out split, fixed before modelling.

    Stratification uses price quintiles of the labelled train set only.
    The hold-out half is never used for tuning or model selection.
    """
    bins = pd.qcut(y, q=5, labels=False, duplicates="drop")
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=holdout_fraction, random_state=seed)
    dev_idx, hold_idx = next(splitter.split(np.zeros(len(y)), bins))
    return np.sort(dev_idx), np.sort(hold_idx)


def download_data(dest_dir: str | Path) -> dict:
    """Download train/test CSVs, preferring official Kaggle via kagglehub.

    Falls back to a public GitHub mirror of the same two files. Either way
    the SHA-256 pins in ``constants.py`` are verified before anything is
    accepted; a mismatch is a hard error, not a silent substitution.
    """
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    target_train, target_test = dest / "train.csv", dest / "test.csv"

    try:  # official path, only if the user configured Kaggle credentials
        import kagglehub  # type: ignore[import-not-found]

        downloaded = Path(
            kagglehub.competition_download("house-prices-advanced-regression-techniques")
        )
        log.info("kagglehub download at %s", downloaded)
        for name in ("train.csv", "test.csv"):
            src = downloaded / name
            if src.exists():
                pd.read_csv(src).to_csv(dest / name, index=False)
        raise RuntimeError("kagglehub download did not contain both CSVs")
    except ImportError:
        log.info("kagglehub not installed; using verified mirror fallback")
    except Exception as exc:  # noqa: BLE001 - fall through to mirror
        log.warning("Official Kaggle download unavailable (%s); using mirror fallback", exc)

    for filename, expected_hash, is_train in [
        ("train.csv", EXPECTED_TRAIN_SHA256, True),
        ("test.csv", EXPECTED_TEST_SHA256, False),
    ]:
        url = f"{MIRROR_BASE_URL}/{filename}"
        log.info("Downloading %s", url)
        urllib.request.urlretrieve(url, dest / filename)  # noqa: S310 - pinned https host
        digest = sha256_file(dest / filename)
        if digest != expected_hash:
            raise RuntimeError(
                f"Downloaded {filename} hash mismatch ({digest} != {expected_hash}); "
                f"refusing to use unverified data. Get the files from {OFFICIAL_DATA_URL}."
            )
        df = pd.read_csv(dest / filename)
        validate_dataframe(df, is_train=is_train, source=str(dest / filename))

    return {
        "train": check_official_fingerprint(target_train, is_train=True),
        "test": check_official_fingerprint(target_test, is_train=False),
    }
