"""Column contracts and semantic mappings for the Ames Housing dataset.

Every list here derives from the official Kaggle ``data_description.txt`` /
De Cock (2011) data dictionary, not from statistics fitted to this project's
data splits. Fitted statistics (medians, modes, encoders, scalers) live
exclusively inside sklearn transformers in :mod:`house_price.preprocessing`,
so they are always learned on training folds only.
"""

from __future__ import annotations

ID_COL = "Id"
TARGET_COL = "SalePrice"
UNKNOWN_CODE = -1  # explicit code for unseen ordinal levels (never silent NaN)

# All 79 explanatory columns of the official Kaggle train/test files.
FEATURE_COLUMNS = [
    "MSSubClass",
    "MSZoning",
    "LotFrontage",
    "LotArea",
    "Street",
    "Alley",
    "LotShape",
    "LandContour",
    "Utilities",
    "LotConfig",
    "LandSlope",
    "Neighborhood",
    "Condition1",
    "Condition2",
    "BldgType",
    "HouseStyle",
    "OverallQual",
    "OverallCond",
    "YearBuilt",
    "YearRemodAdd",
    "RoofStyle",
    "RoofMatl",
    "Exterior1st",
    "Exterior2nd",
    "MasVnrType",
    "MasVnrArea",
    "ExterQual",
    "ExterCond",
    "Foundation",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinSF1",
    "BsmtFinType2",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "Heating",
    "HeatingQC",
    "CentralAir",
    "Electrical",
    "1stFlrSF",
    "2ndFlrSF",
    "LowQualFinSF",
    "GrLivArea",
    "BsmtFullBath",
    "BsmtHalfBath",
    "FullBath",
    "HalfBath",
    "BedroomAbvGr",
    "KitchenAbvGr",
    "KitchenQual",
    "TotRmsAbvGrd",
    "Functional",
    "Fireplaces",
    "FireplaceQu",
    "GarageType",
    "GarageYrBlt",
    "GarageFinish",
    "GarageCars",
    "GarageArea",
    "GarageQual",
    "GarageCond",
    "PavedDrive",
    "WoodDeckSF",
    "OpenPorchSF",
    "EnclosedPorch",
    "3SsnPorch",
    "ScreenPorch",
    "PoolArea",
    "PoolQC",
    "Fence",
    "MiscFeature",
    "MiscVal",
    "MoSold",
    "YrSold",
    "SaleType",
    "SaleCondition",
]

# Raw numeric columns (MSSubClass is a dwelling-class *code*: treated nominal).
NUMERIC_FEATURES = [
    "LotFrontage",
    "LotArea",
    "OverallQual",
    "OverallCond",
    "YearBuilt",
    "YearRemodAdd",
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "LowQualFinSF",
    "GrLivArea",
    "BsmtFullBath",
    "BsmtHalfBath",
    "FullBath",
    "HalfBath",
    "BedroomAbvGr",
    "KitchenAbvGr",
    "TotRmsAbvGrd",
    "Fireplaces",
    "GarageYrBlt",
    "GarageCars",
    "GarageArea",
    "WoodDeckSF",
    "OpenPorchSF",
    "EnclosedPorch",
    "3SsnPorch",
    "ScreenPorch",
    "PoolArea",
    "MiscVal",
    "MoSold",
    "YrSold",
]

# String columns whose missing value means "the property does not have this
# attribute" (data dictionary: NA = absent). Filled with the token "None",
# which is also a genuine level in the ordinal maps below.
SEMANTIC_NONE_CATEGORICAL = [
    "Alley",
    "MasVnrType",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "PoolQC",
]

# Numeric columns whose missing value means "absent attribute" -> 0.
SEMANTIC_ZERO_NUMERIC = [
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "BsmtFullBath",
    "BsmtHalfBath",
    "GarageCars",
    "GarageArea",
    "Fireplaces",
    "WoodDeckSF",
    "OpenPorchSF",
    "EnclosedPorch",
    "3SsnPorch",
    "ScreenPorch",
    "PoolArea",
    "MiscVal",
]

QUALITY_MAP = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}

ORDINAL_MAPS = {
    "ExterQual": QUALITY_MAP,
    "ExterCond": QUALITY_MAP,
    "BsmtQual": QUALITY_MAP,
    "BsmtCond": QUALITY_MAP,
    "HeatingQC": QUALITY_MAP,
    "KitchenQual": QUALITY_MAP,
    "FireplaceQu": QUALITY_MAP,
    "GarageQual": QUALITY_MAP,
    "GarageCond": QUALITY_MAP,
    "PoolQC": QUALITY_MAP,
    "BsmtExposure": {"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "BsmtFinType1": {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "BsmtFinType2": {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "Functional": {
        "Sal": 1,
        "Sev": 2,
        "Maj2": 3,
        "Maj1": 4,
        "Mod": 5,
        "Min1": 6,
        "Min2": 7,
        "Typ": 8,
    },
    "GarageFinish": {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3},
    "LandSlope": {"Sev": 1, "Mod": 2, "Gtl": 3},
    "PavedDrive": {"N": 0, "P": 1, "Y": 2},
}

ORDINAL_FEATURES = sorted(ORDINAL_MAPS)

# Nominal string/code columns -> one-hot ("ignore" for unseen levels).
NOMINAL_FEATURES = [
    c for c in FEATURE_COLUMNS if c not in NUMERIC_FEATURES and c not in ORDINAL_MAPS
]

# Row-wise engineered features (stateless; see features.py for hypotheses).
ENGINEERED_FEATURES = [
    "TotalSF",
    "TotalBathrooms",
    "TotalPorchSF",
    "HouseAge",
    "RemodAge",
    "GarageAge",
    "IsRemodeled",
    "IsNewConstruction",
    "HasPool",
    "HasGarage",
    "HasBasement",
    "HasFireplace",
    "HasSecondFloor",
    "QualityWeightedArea",
    "LivingAreaPerRoom",
    "BasementFinishedRatio",
    "AgeQualityInteraction",
    "LogGrLivArea",
    "MoSoldSin",
    "MoSoldCos",
]

MISSING_INDICATOR_FEATURES = [
    "LotFrontage_is_missing",
    "GarageYrBlt_is_missing",
    "MasVnrArea_is_missing",
]

# Expected official Kaggle shapes (data contract; see data.py).
EXPECTED_TRAIN_SHAPE = (1460, 81)
EXPECTED_TEST_SHAPE = (1459, 80)
EXPECTED_TRAIN_SHA256 = "1e18addf81e5e4d347cc17ee6075bbe4a42b7fa26b9e5b063e8f692a5f929d41"
EXPECTED_TEST_SHA256 = "8fdd3d829d4d986b58f845c9553b225e67dd8383624d90fb6ca1d4bed5798c1e"

OFFICIAL_DATA_URL = (
    "https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data"
)
# Public mirror of the two Kaggle CSVs, used only as a download fallback.
# Integrity is enforced by the SHA-256 pins above, not by trust in the host.
MIRROR_BASE_URL = (
    "https://raw.githubusercontent.com/mkbehbehani/"
    "spark-advanced-regression-kaggle/master/source-data"
)
