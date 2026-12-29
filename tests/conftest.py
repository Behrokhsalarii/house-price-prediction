"""Synthetic, schema-valid Ames-shaped data for tests (no Kaggle download needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from house_price.constants import FEATURE_COLUMNS

_CATEGORICAL_CHOICES = {
    "MSZoning": ["RL", "RM", "FV", "C (all)", "RH"],
    "Street": ["Pave", "Grvl"],
    "Alley": [np.nan, "Grvl", "Pave"],
    "LotShape": ["Reg", "IR1", "IR2", "IS"],
    "LandContour": ["Lvl", "Bnk", "HLS", "Low"],
    "Utilities": ["AllPub", "NoSeWa"],
    "LotConfig": ["Inside", "Corner", "CulDSac", "FR2", "FR3"],
    "LandSlope": ["Gtl", "Mod", "Sev"],
    "Neighborhood": ["NAmes", "Edwards", "BrkSide", "CollgCr", "OldTown"],
    "Condition1": ["Norm", "Feedr", "PosA", "Artery"],
    "Condition2": ["Norm", "Feedr", "PosN"],
    "BldgType": ["1Fam", "Twnhs", "Duplex", "2fmCon"],
    "HouseStyle": ["1Story", "2Story", "1.5Fin", "SLvl"],
    "RoofStyle": ["Gable", "Hip"],
    "RoofMatl": ["CompShg", "WdShngl", "Membran"],
    "Exterior1st": ["VinylSd", "HdBoard", "BrkFace"],
    "Exterior2nd": ["VinylSd", "HdBoard", "BrkFace"],
    "MasVnrType": [np.nan, "BrkFace", "Stone", "None"],
    "ExterQual": ["TA", "Gd", "Ex", "Fa"],
    "ExterCond": ["TA", "Gd", "Fa"],
    "Foundation": ["PConc", "CBlock", "BrkTil"],
    "BsmtQual": [np.nan, "TA", "Gd", "Fa", "Ex"],
    "BsmtCond": [np.nan, "TA", "Gd", "Fa"],
    "BsmtExposure": [np.nan, "No", "Mn", "Av", "Gd"],
    "BsmtFinType1": [np.nan, "Unf", "Rec", "ALQ", "GLQ", "LwQ"],
    "BsmtFinType2": [np.nan, "Unf", "Rec", "BLQ"],
    "Heating": ["GasA", "GasW", "Wall"],
    "HeatingQC": ["Ex", "Gd", "TA", "Fa"],
    "CentralAir": ["Y", "N"],
    "Electrical": ["SBrkr", "FuseF", "FuseA"],
    "KitchenQual": ["TA", "Gd", "Ex", "Fa"],
    "Functional": ["Typ", "Min1", "Maj1", "Mod"],
    "FireplaceQu": [np.nan, "Gd", "TA", "Fa", "Ex"],
    "GarageType": [np.nan, "Attchd", "Detchd", "Basment"],
    "GarageFinish": [np.nan, "Unf", "RFn", "Fin"],
    "GarageQual": [np.nan, "TA", "Gd", "Fa"],
    "GarageCond": [np.nan, "TA", "Gd", "Fa"],
    "PavedDrive": ["Y", "P", "N"],
    "PoolQC": [np.nan, "Gd", "TA", "Ex"],
    "Fence": [np.nan, "MnPrv", "GdPrv", "GdWo"],
    "MiscFeature": [np.nan, "Shed", "Gar2", "Othr"],
    "SaleType": ["WD", "New", "COD", "ConLD"],
    "SaleCondition": ["Partial", "Normal", "Abnorml", "Alloca"],
}

_NUMERIC_RANGES = {
    "LotFrontage": (40, 120),
    "LotArea": (3000, 15000),
    "OverallQual": (3, 10),
    "OverallCond": (3, 9),
    "YearBuilt": (1950, 2008),
    "YearRemodAdd": (1950, 2010),
    "MasVnrArea": (0, 500),
    "BsmtFinSF1": (0, 900),
    "BsmtFinSF2": (0, 300),
    "BsmtUnfSF": (0, 900),
    "TotalBsmtSF": (500, 2000),
    "1stFlrSF": (600, 1800),
    "2ndFlrSF": (0, 1200),
    "LowQualFinSF": (0, 200),
    "GrLivArea": (700, 3200),
    "BsmtFullBath": (0, 2),
    "BsmtHalfBath": (0, 1),
    "FullBath": (1, 3),
    "HalfBath": (0, 1),
    "BedroomAbvGr": (2, 5),
    "KitchenAbvGr": (1, 2),
    "TotRmsAbvGrd": (4, 10),
    "Fireplaces": (0, 2),
    "GarageYrBlt": (1950, 2009),
    "GarageCars": (0, 3),
    "GarageArea": (200, 700),
    "WoodDeckSF": (0, 300),
    "OpenPorchSF": (0, 200),
    "EnclosedPorch": (0, 200),
    "3SsnPorch": (0, 100),
    "ScreenPorch": (0, 200),
    "PoolArea": (0, 500),
    "MiscVal": (0, 1000),
    "MoSold": (1, 12),
    "YrSold": (2006, 2010),
}


def make_synthetic_housing(
    n: int = 120, seed: int = 0, *, with_target: bool = True
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {"Id": np.arange(1, n + 1)}
    for col in FEATURE_COLUMNS:
        if col in _CATEGORICAL_CHOICES:
            choices = _CATEGORICAL_CHOICES[col]
            data[col] = np.array(rng.choice(choices, size=n), dtype=object)
        elif col == "MSSubClass":
            data[col] = rng.choice([20, 30, 60, 70, 80, 120, 160, 180, 190], size=n)
        elif col == "Utilities":
            data[col] = rng.choice(["AllPub", "NoSeWa"], size=n, p=[0.995, 0.005])
        else:
            lo, hi = _NUMERIC_RANGES[col]
            data[col] = (
                rng.integers(lo, hi + 1, size=n)
                if col not in ("LotFrontage",)
                else rng.integers(lo, hi + 1, size=n)
            )
    # Semantic absences kept consistent: no garage -> garage fields missing
    no_garage = np.asarray(pd.isna(data["GarageType"]))
    garage_yr = pd.Series(data["GarageYrBlt"], dtype=float)
    garage_yr[no_garage] = np.nan
    data["GarageYrBlt"] = garage_yr.to_numpy(dtype=float)
    garage_fin = pd.Series(np.array(data["GarageFinish"], dtype=object), dtype=object)
    garage_fin[no_garage] = np.nan
    data["GarageFinish"] = garage_fin.to_numpy(dtype=object)
    data["GarageCars"] = np.where(no_garage, 0, data["GarageCars"])
    # LotFrontage: a few NaNs (group-median territory)
    lf = data["LotFrontage"].astype(float)
    lf[rng.random(n) < 0.08] = np.nan
    data["LotFrontage"] = lf
    df = pd.DataFrame(data)
    if with_target:
        price = (
            40_000 + 15_000 * df["OverallQual"] + 55 * df["GrLivArea"] + rng.normal(0, 12_000, n)
        )
        df["SalePrice"] = np.clip(price, 20_000, 800_000).round(-3)
    return df


@pytest.fixture()
def synthetic_train() -> pd.DataFrame:
    return make_synthetic_housing(160, seed=0, with_target=True)


@pytest.fixture()
def synthetic_test() -> pd.DataFrame:
    df = make_synthetic_housing(40, seed=1, with_target=False)
    df["Id"] = np.arange(2001, 2001 + len(df))
    # unseen levels on purpose: robustness tests rely on these
    df.loc[df.index[0], "ExterQual"] = "ZzUnseen"
    df.loc[df.index[1], "Neighborhood"] = "Nowhere"
    return df
