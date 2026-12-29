from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from house_price.data import raw_scale_outlier_mask, validate_dataframe
from house_price.features import FeatureEngineer
from house_price.preprocessing import SemanticImputer


def test_semantic_none_and_zero_fill(synthetic_train):
    out = SemanticImputer().fit_transform(FeatureEngineer().fit_transform(synthetic_train))
    # Absent-attribute categoricals become the informative token "None"
    assert not out["PoolQC"].isna().any()
    # No silent NaNs anywhere in modelled columns
    assert not out.isna().any().any()


def test_all_nan_lotfrontage_group_falls_back_to_global(synthetic_train):
    train = synthetic_train.copy()
    # Make one neighborhood's LotFrontage entirely missing in TRAIN
    train.loc[train["Neighborhood"] == "NAmes", "LotFrontage"] = np.nan
    imputer = SemanticImputer().fit(FeatureEngineer().fit_transform(train))
    assert "NAmes" not in imputer.lotfrontage_group_median_ or np.isnan(
        imputer.lotfrontage_group_median_.get("NAmes", np.nan)
    )
    probe = synthetic_train.iloc[[0]].copy()
    probe["Neighborhood"] = "NAmes"
    probe["LotFrontage"] = np.nan
    out = imputer.transform(FeatureEngineer().fit_transform(probe))
    assert np.isfinite(out.iloc[0]["LotFrontage"])
    assert out.iloc[0]["LotFrontage"] == imputer.global_lotfrontage_median_


def test_garage_year_without_garage_is_not_year_zero(synthetic_train):
    out = SemanticImputer().fit_transform(FeatureEngineer().fit_transform(synthetic_train))
    no_garage = out["GarageType"].astype(str) == "None"
    if no_garage.any():
        assert (out.loc[no_garage, "GarageYrBlt"] == out.loc[no_garage, "YrSold"]).all()
        assert (out.loc[no_garage, "GarageAge"] == 0).all()


def test_outlier_rule_uses_raw_scale(synthetic_train):
    frame = pd.DataFrame(
        {
            "GrLivArea": [4500, 4500, 3000, 5000],
            "SalePrice": [200_000, 400_000, 150_000, 299_999],
        }
    )
    mask = raw_scale_outlier_mask(frame)
    assert mask.tolist() == [True, False, False, True]
    # On the log1p scale the identical rule uses log1p(300000) ~= 12.6115 (F-02 fix)
    assert np.log1p(300_000) == pytest.approx(12.6115, abs=1e-3)
    log_mask = (frame["GrLivArea"] > 4000) & (np.log1p(frame["SalePrice"]) < np.log1p(300_000))
    assert log_mask.tolist() == mask.tolist()


def test_data_contract_rejects_bad_frames(synthetic_train):
    bad = synthetic_train.copy()
    bad.loc[bad.index[1], "Id"] = bad.loc[bad.index[0], "Id"]
    with pytest.raises(ValueError, match="duplicate"):
        validate_dataframe(bad, is_train=True, source="test")
    bad2 = synthetic_train.copy()
    bad2.loc[bad2.index[0], "SalePrice"] = 0
    with pytest.raises(ValueError, match="> 0"):
        validate_dataframe(bad2, is_train=True, source="test")
    missing = synthetic_train.drop(columns=["GrLivArea"])
    with pytest.raises(ValueError, match="missing required"):
        validate_dataframe(missing, is_train=True, source="test")
