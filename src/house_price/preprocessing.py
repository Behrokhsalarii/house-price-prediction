"""Leakage-free preprocessing: ONE sklearn Pipeline per model family.

Every fitted statistic (LotFrontage group medians, numeric medians,
categorical modes/dominant levels, encoders, PowerTransformer, RobustScaler)
is learned in ``fit`` on training rows only. ``transform`` is a pure function
of (fitted state, row) — perturbing validation rows cannot change fitted
state (proven by ``tests/test_no_leakage.py``, rule R1).

Two family branches (rule R9):
* ``tree``   - imputation + encoding only (trees are scale/monotonic invariant)
* ``linear`` - additionally SafePowerTransformer (fitted skew correction, per-column fallback) ->
               RobustScaler; required for kernel methods (rule: F-05 fix)
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)

from .constants import (
    ENGINEERED_FEATURES,
    FEATURE_COLUMNS,
    MISSING_INDICATOR_FEATURES,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    ORDINAL_FEATURES,
    ORDINAL_MAPS,
    SEMANTIC_NONE_CATEGORICAL,
    SEMANTIC_ZERO_NUMERIC,
    UNKNOWN_CODE,
)
from .features import FeatureEngineer

_CATEGORICAL_ALL = NOMINAL_FEATURES + ORDINAL_FEATURES


class SemanticImputer(BaseEstimator, TransformerMixin):
    """Data-dictionary-driven imputation, fitted on train rows only.

    * absent-attribute categoricals -> "None" (informative, not missing-at-random)
    * absent-attribute numerics    -> 0 (+ missingness indicators where useful)
    * LotFrontage                  -> Neighborhood median (train-fitted),
                                      global train median as fallback, then 0
    * GarageYrBlt without a garage -> YrSold (row-wise; no synthetic year 0)
    * everything else              -> train median (numeric) / train mode (cat.)
    * near-constant categoricals (>99% one level in train, e.g. Utilities)
                                     -> collapsed to their train-dominant level
    Unseen levels are never turned into silent NaN: a final assertive check
    raises if any NaN would survive.
    """

    def __init__(
        self,
        add_missing_indicators: bool = True,
        near_constant_threshold: float = 0.99,
    ):
        self.add_missing_indicators = add_missing_indicators
        self.near_constant_threshold = near_constant_threshold

    # -- fitted state (learned in fit, on training rows only) -------------
    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("SemanticImputer expects a pandas DataFrame")
        self.feature_names_in_ = np.array(list(X.columns), dtype=object)

        lot = (
            pd.to_numeric(X["LotFrontage"], errors="coerce")
            if "LotFrontage" in X
            else pd.Series(dtype=float)
        )
        self.global_lotfrontage_median_ = float(lot.median()) if lot.notna().any() else 0.0
        if "Neighborhood" in X:
            grouped = lot.groupby(X["Neighborhood"].astype(str)).median()
            self.lotfrontage_group_median_ = grouped.to_dict()
        else:
            self.lotfrontage_group_median_ = {}

        self.numeric_median_ = {}
        for col in NUMERIC_FEATURES:
            if col in X:
                s = pd.to_numeric(X[col], errors="coerce")
                self.numeric_median_[col] = float(s.median()) if s.notna().any() else 0.0

        self.categorical_mode_ = {}
        self.dominant_level_ = {}
        self.constant_columns_ = []
        for col in _CATEGORICAL_ALL:
            if col not in X:
                continue
            counts = X[col].dropna().astype(str).value_counts(normalize=True)
            if counts.empty:
                self.categorical_mode_[col] = "missing"
                continue
            self.categorical_mode_[col] = str(counts.idxmax())
            self.dominant_level_[col] = str(counts.idxmax())
            if float(counts.max()) > self.near_constant_threshold:
                self.constant_columns_.append(col)
        return self

    def get_feature_names_out(self, input_features=None):
        names = list(input_features) if input_features is not None else list(self.feature_names_in_)
        if self.add_missing_indicators:
            names += [c for c in MISSING_INDICATOR_FEATURES if c not in names]
        return np.array(names, dtype=object)

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("SemanticImputer expects a pandas DataFrame")
        out = X.copy()

        # Informative missingness indicators (row-wise, computed BEFORE filling)
        if self.add_missing_indicators:
            for col, name in [
                ("LotFrontage", "LotFrontage_is_missing"),
                ("GarageYrBlt", "GarageYrBlt_is_missing"),
                ("MasVnrArea", "MasVnrArea_is_missing"),
            ]:
                out[name] = out[col].isna().astype(int) if col in out else 0

        for col in SEMANTIC_NONE_CATEGORICAL:
            if col in out:
                out[col] = out[col].fillna("None")
        for col in SEMANTIC_ZERO_NUMERIC:
            if col in out:
                out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0)

        # GarageYrBlt: homes without a garage get YrSold (age 0 via GarageAge),
        # never year 0 and never the median garage year of other homes.
        if "GarageYrBlt" in out and "GarageType" in out:
            no_garage = out["GarageType"].astype(str) == "None"
            yr = (
                pd.to_numeric(out.get("YrSold"), errors="coerce")
                if "YrSold" in out
                else pd.Series(np.nan, index=out.index)
            )
            out.loc[no_garage, "GarageYrBlt"] = yr[no_garage]

        # LotFrontage: train-fitted Neighborhood median, global fallback.
        if "LotFrontage" in out:
            lf = pd.to_numeric(out["LotFrontage"], errors="coerce")
            need = lf.isna()
            if need.any() and "Neighborhood" in out:
                grouped_fill = (
                    out.loc[need, "Neighborhood"].astype(str).map(self.lotfrontage_group_median_)
                )
                lf.loc[need] = grouped_fill
            lf = lf.fillna(self.global_lotfrontage_median_).fillna(0.0)
            out["LotFrontage"] = lf

        for col, median in self.numeric_median_.items():
            if col in out:
                out[col] = pd.to_numeric(out[col], errors="coerce").fillna(median)
        for col, mode in self.categorical_mode_.items():
            if col in out:
                out[col] = out[col].fillna(mode)
        for col in self.constant_columns_:
            if col in out:
                out[col] = self.dominant_level_[col]

        remaining = [c for c in FEATURE_COLUMNS if c in out and out[c].isna().any()]
        if remaining:
            raise ValueError(
                f"SemanticImputer: NaNs survived imputation in {remaining}; "
                "refusing to propagate them silently (rule R7). "
                "Check for unexpected input levels/dtypes."
            )
        return out


class OrdinalMapperUnknownSafe(BaseEstimator, TransformerMixin):
    """Map ranked quality/condition scales; unseen levels -> UNKNOWN_CODE."""

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.array(list(X.columns), dtype=object)
            self.ordinal_columns_ = [c for c in ORDINAL_FEATURES if c in X.columns]
        else:
            self.ordinal_columns_ = list(ORDINAL_FEATURES)
        return self

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.array(list(input_features), dtype=object)
        return np.array(list(self.feature_names_in_), dtype=object)

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("OrdinalMapperUnknownSafe expects a pandas DataFrame")
        out = X.copy()
        for col, mapping in ORDINAL_MAPS.items():
            if col in out:
                mapped = out[col].astype(str).map(mapping)
                # "nan" strings / unseen labels / NaN -> explicit unknown code.
                out[col] = mapped.fillna(UNKNOWN_CODE).astype(float)
        return out


class SafePowerTransformer(BaseEstimator, TransformerMixin):
    """Per-column Yeo-Johnson with passthrough fallback (fitted on train only).

    sklearn's PowerTransformer fits one lambda per column via Brent search
    and raises ``BracketError`` for constant / binary / extremely discrete
    columns, and can overflow for out-of-range inputs. In a CV pipeline that
    would crash a whole fold. This wrapper therefore, per column:
    passes constant/binary columns through unchanged, catches any
    optimisation failure and passes that column through, clips inputs to
    the train-fitted range before transforming, and replaces any
    non-finite output with the (clipped) raw value. Deterministic and
    clone-safe; RobustScaler downstream handles the remaining scale.
    """

    def __init__(self, standardize: bool = False):
        self.standardize = standardize

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self.n_features_in_ = X.shape[1]
        self.transformers_ = []
        self.range_ = []
        for j in range(X.shape[1]):
            col = X[:, j]
            lo, hi = float(np.nanmin(col)), float(np.nanmax(col))
            self.range_.append((lo, hi))
            unique = np.unique(col[np.isfinite(col)])
            if len(unique) < 3 or lo == hi:
                self.transformers_.append(None)
                continue
            try:
                pt = PowerTransformer(method="yeo-johnson", standardize=self.standardize)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    pt.fit(col.reshape(-1, 1))
                if not np.isfinite(pt.lambdas_).all():
                    raise ValueError("non-finite lambda")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    probe = pt.transform(col.reshape(-1, 1)).ravel()
                # Reject pathological lambdas (e.g. zero-inflated columns can
                # optimise to astronomically large transformed values that
                # would destroy every downstream linear/kernel model).
                if (
                    not np.isfinite(probe).all()
                    or float(np.max(np.abs(probe))) > 1e6
                    or float(np.percentile(probe, 75) - np.percentile(probe, 25)) == 0.0
                ):
                    raise ValueError("pathological Yeo-Johnson transform rejected")
                self.transformers_.append(pt)
            except Exception:  # noqa: BLE001 - fall back to passthrough for this column
                self.transformers_.append(None)
        self.lambdas_ = np.array(
            [float(pt.lambdas_[0]) if pt is not None else np.nan for pt in self.transformers_]
        )
        return self

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.array(list(input_features), dtype=object)
        return np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        out = X.copy()
        for j, pt in enumerate(self.transformers_):
            if pt is None:
                continue
            lo, hi = self.range_[j]
            clipped = np.clip(X[:, j], lo, hi)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                with np.errstate(over="ignore", invalid="ignore"):
                    transformed = pt.transform(clipped.reshape(-1, 1)).ravel()
            bad = ~np.isfinite(transformed)
            if bad.any():
                transformed = transformed.copy()
                transformed[bad] = clipped[bad]
            out[:, j] = transformed
        return out


def _numeric_columns(add_engineered: bool) -> list[str]:
    cols = [c for c in NUMERIC_FEATURES if c != "MoSold"]  # MoSold -> sin/cos (or dropped)
    if not add_engineered:
        cols.append("MoSold")
    cols += ORDINAL_FEATURES  # mapped to numeric codes by OrdinalMapperUnknownSafe
    cols += MISSING_INDICATOR_FEATURES
    if add_engineered:
        cols += ENGINEERED_FEATURES
    return [c for c in cols if c not in ("MoSoldSin", "MoSoldCos") or add_engineered]


# Continuous, non-sparse columns eligible for fitted skew correction.
# Zero-inflated / discrete / binary / ordinal columns deliberately bypass
# PowerTransformer: a Brent lambda search on such columns is unstable
# (measured: transformed magnitudes up to 1e40 on Ames) and they are
# handled by the StandardScaler branch instead.
POWER_FEATURES = [
    "LotFrontage",
    "LotArea",
    "1stFlrSF",
    "2ndFlrSF",
    "TotalBsmtSF",
    "GrLivArea",
    "TotalSF",
    "QualityWeightedArea",
    "LivingAreaPerRoom",
    "HouseAge",
    "RemodAge",
    "GarageAge",
    "AgeQualityInteraction",
]


def _column_transformer(
    kind: str, min_frequency: int, add_engineered: bool, exclude_columns: tuple = ()
) -> ColumnTransformer:
    numeric_cols = [c for c in _numeric_columns(add_engineered) if c not in exclude_columns]
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=min_frequency,
                    sparse_output=False,
                ),
            ),
        ]
    )
    if kind == "tree":
        transformers = [
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_cols),
            ("cat", categorical_pipe, NOMINAL_FEATURES),
        ]
    elif kind in ("linear", "kernel", "linear_nopower"):
        power_cols = [c for c in POWER_FEATURES if c in numeric_cols]
        rest_cols = [c for c in numeric_cols if c not in power_cols]
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if kind in ("linear", "kernel"):
            steps.append(("power", SafePowerTransformer(standardize=False)))
        steps.append(("scaler", RobustScaler()))
        transformers = [
            ("num_power", Pipeline(steps), power_cols),
            (
                "num_rest",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                rest_cols,
            ),
            ("cat", categorical_pipe, NOMINAL_FEATURES),
        ]
    else:
        raise ValueError(
            f"Unknown preprocessing kind {kind!r}; expected tree|linear|kernel|linear_nopower"
        )
    return ColumnTransformer(transformers, remainder="drop")


def make_pipeline(
    model, *, kind: str = "tree", min_frequency: int = 5, add_engineered: bool = True
) -> Pipeline:
    """Full leakage-free pipeline: engineer -> semantic impute -> ordinal -> encode -> model."""
    return Pipeline(
        [
            ("features", FeatureEngineer(add_engineered=add_engineered)),
            ("semantic", SemanticImputer()),
            ("ordinal", OrdinalMapperUnknownSafe()),
            ("preprocess", _column_transformer(kind, min_frequency, add_engineered)),
            ("model", model),
        ]
    )


def make_blanket_pipeline(model, *, min_frequency: int = 5) -> Pipeline:
    """Ablation E4 control: blanket median/mode imputation (no semantics)."""
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore", min_frequency=min_frequency, sparse_output=False
                ),
            ),
        ]
    )
    pre = ColumnTransformer(
        [
            ("num", numeric_pipe, [c for c in NUMERIC_FEATURES if c != "MoSold"]),
            ("cat", categorical_pipe, NOMINAL_FEATURES + ORDINAL_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("features", FeatureEngineer(add_engineered=True)),
            ("preprocess", pre),
            ("model", model),
        ]
    )
