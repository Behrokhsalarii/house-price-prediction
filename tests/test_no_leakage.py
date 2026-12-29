"""R1 proof: perturbing validation rows must not change ANY fitted statistic."""

from __future__ import annotations

import numpy as np

from house_price.constants import ORDINAL_FEATURES
from house_price.features import FeatureEngineer
from house_price.preprocessing import OrdinalMapperUnknownSafe, SemanticImputer


def test_semantic_imputer_perturbation_invariance(synthetic_train):
    train = synthetic_train.iloc[:100].copy()
    valid = synthetic_train.iloc[100:].copy()
    imputer = SemanticImputer().fit(FeatureEngineer().fit_transform(train))
    fitted_before = (
        dict(imputer.lotfrontage_group_median_),
        dict(imputer.numeric_median_),
        dict(imputer.categorical_mode_),
        imputer.global_lotfrontage_median_,
        list(imputer.constant_columns_),
    )
    probe = valid.iloc[[0]]
    probe_before = imputer.transform(FeatureEngineer().fit_transform(probe))

    # Aggressively perturb every validation row, then re-transform the probe.
    perturbed = valid.copy()
    perturbed["LotFrontage"] = 99999.0
    perturbed["OverallQual"] = 1
    perturbed["Neighborhood"] = "Edwards"
    imputer.transform(FeatureEngineer().fit_transform(perturbed))
    probe_after = imputer.transform(FeatureEngineer().fit_transform(probe))

    fitted_after = (
        dict(imputer.lotfrontage_group_median_),
        dict(imputer.numeric_median_),
        dict(imputer.categorical_mode_),
        imputer.global_lotfrontage_median_,
        list(imputer.constant_columns_),
    )
    assert fitted_after == fitted_before
    # The probe row's transformed values are identical: no validation leakage.
    assert np.allclose(
        probe_before.select_dtypes(include=[float, int]).to_numpy(dtype=float),
        probe_after.select_dtypes(include=[float, int]).to_numpy(dtype=float),
        equal_nan=True,
    )


def test_ordinal_mapper_is_stateless_for_unseen_levels(synthetic_train):
    mapper = OrdinalMapperUnknownSafe().fit(synthetic_train)
    frame = synthetic_train.iloc[:3].copy()
    frame.loc[frame.index[0], "ExterQual"] = "BrandNewLevel"
    out = mapper.transform(frame)
    assert out.loc[frame.index[0], "ExterQual"] == -1.0  # UNKNOWN_CODE, never NaN
    assert not out[ORDINAL_FEATURES].isna().any().any()


def test_feature_engineering_is_row_wise(synthetic_train):
    engineer = FeatureEngineer()
    whole = engineer.fit_transform(synthetic_train)
    single = engineer.transform(synthetic_train.iloc[[7]])
    for col in ["TotalSF", "HouseAge", "GarageAge", "QualityWeightedArea", "MoSoldSin"]:
        assert whole.loc[synthetic_train.index[7], col] == single.iloc[0][col]
