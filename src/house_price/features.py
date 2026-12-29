"""Stateless, row-wise feature engineering.

Every feature here is a pure per-row function of that row's raw values:
no medians, modes or any other fitted statistic is involved, so the same
code path is safe at train and inference time and cannot leak (rule R1).
Each feature carries a one-line domain hypothesis, validated by the
ablation experiment E6 in ``experiments.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .constants import FEATURE_COLUMNS


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce")


def _zero_filled(df: pd.DataFrame, col: str) -> pd.Series:
    return _num(df, col).fillna(0)


def add_features(df: pd.DataFrame, *, add_engineered: bool = True) -> pd.DataFrame:
    """Return a copy of ``df`` with engineered columns added (row-wise only).

    Hypotheses: TotalSF - total finished area drives price better than any
    single floor; TotalBathrooms - weighted bath count proxies fixture
    quality; HouseAge/RemodAge - depreciation & renovation recency;
    QualityWeightedArea - big *and* well-built homes command a premium;
    LivingAreaPerRoom - spaciousness beyond raw size; BasementFinishedRatio
    - finished basement share; AgeQualityInteraction - old-but-high-quality
    vs old-and-poor stock behave differently; LogGrLivArea - diminishing
    returns to size; MoSoldSin/Cos - seasonal sale cycle.
    """
    out = df.copy()
    missing = [c for c in FEATURE_COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(f"Feature engineering needs columns {missing}; got {list(out.columns)}")
    # MSSubClass is a dwelling-class code, not a quantity.
    out["MSSubClass"] = out["MSSubClass"].astype(str)
    if not add_engineered:
        return out

    basement = _zero_filled(out, "TotalBsmtSF")
    out["TotalSF"] = _zero_filled(out, "1stFlrSF") + _zero_filled(out, "2ndFlrSF") + basement
    out["TotalBathrooms"] = (
        _zero_filled(out, "FullBath")
        + 0.5 * _zero_filled(out, "HalfBath")
        + _zero_filled(out, "BsmtFullBath")
        + 0.5 * _zero_filled(out, "BsmtHalfBath")
    )
    out["TotalPorchSF"] = sum(
        _zero_filled(out, c)
        for c in ["WoodDeckSF", "OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch"]
    )
    yr_sold = _num(out, "YrSold")
    out["HouseAge"] = yr_sold - _num(out, "YearBuilt")
    out["RemodAge"] = yr_sold - _num(out, "YearRemodAdd")
    out["IsRemodeled"] = (_num(out, "YearRemodAdd") > _num(out, "YearBuilt")).astype(int)
    out["IsNewConstruction"] = (out["HouseAge"] <= 1).astype(int)

    has_garage = out["GarageType"].notna() & (out["GarageType"] != "None")
    garage_yr = _num(out, "GarageYrBlt")
    # No garage -> garage age 0 with HasGarage=0 (never a fake "built in yr 0").
    out["GarageAge"] = np.where(has_garage, yr_sold - garage_yr.fillna(yr_sold), 0)
    out["GarageAge"] = np.clip(out["GarageAge"], 0, None)

    out["HasPool"] = (out["PoolQC"].notna() & (out["PoolQC"] != "None")).astype(int)
    out["HasGarage"] = has_garage.astype(int)
    out["HasBasement"] = (basement > 0).astype(int)
    out["HasFireplace"] = (_zero_filled(out, "Fireplaces") > 0).astype(int)
    out["HasSecondFloor"] = (_zero_filled(out, "2ndFlrSF") > 0).astype(int)

    overall_qual = _num(out, "OverallQual")
    gr_liv = _zero_filled(out, "GrLivArea")
    out["QualityWeightedArea"] = overall_qual * gr_liv
    out["LivingAreaPerRoom"] = gr_liv / _num(out, "TotRmsAbvGrd").clip(lower=1)
    finished_bsmt = _zero_filled(out, "BsmtFinSF1") + _zero_filled(out, "BsmtFinSF2")
    out["BasementFinishedRatio"] = np.where(
        basement > 0, finished_bsmt / basement.replace(0, np.nan), 0.0
    )
    out["AgeQualityInteraction"] = out["HouseAge"] * overall_qual
    out["LogGrLivArea"] = np.log1p(gr_liv.clip(lower=0))
    month = _num(out, "MoSold")
    out["MoSoldSin"] = np.sin(2 * np.pi * month / 12.0)
    out["MoSoldCos"] = np.cos(2 * np.pi * month / 12.0)
    return out


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """sklearn wrapper around :func:`add_features` (stateless, clone-safe)."""

    def __init__(self, add_engineered: bool = True):
        self.add_engineered = add_engineered

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.array(list(X.columns), dtype=object)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureEngineer expects a pandas DataFrame with named columns")
        return add_features(X, add_engineered=self.add_engineered)

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            names = list(input_features)
        elif hasattr(self, "feature_names_in_"):
            names = list(self.feature_names_in_)
        else:
            names = list(FEATURE_COLUMNS)
        if self.add_engineered:
            from .constants import ENGINEERED_FEATURES

            names += [c for c in ENGINEERED_FEATURES if c not in names]
        return np.array(names, dtype=object)
