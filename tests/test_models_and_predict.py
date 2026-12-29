from __future__ import annotations

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

from house_price._factory import make_champion_pipeline
from house_price.evaluate import dollar_predictions
from house_price.models import MODEL_SPECS, build_model
from house_price.predict import load_bundle, predict_dataframe
from house_price.stacking import build_stacking


def test_registry_models_cloneable():
    for name in [
        "dummy_median",
        "ridge",
        "elastic_net",
        "kernel_ridge",
        "random_forest",
        "extra_trees",
        "hist_gradient_boosting",
    ]:
        est = build_model(name, {}, seed=0, n_jobs=1)
        assert clone(est) is not None
        assert name in MODEL_SPECS


def test_stacking_clone_and_cross_val(synthetic_train):
    X = synthetic_train.iloc[:80]
    y = np.log1p(X["SalePrice"].to_numpy(dtype=float))
    stacking = build_stacking(
        ["ridge", "hist_gradient_boosting"],
        tuned_params={},
        seed=0,
        n_jobs=1,
        inner_cv=2,
    )
    assert clone(stacking) is not None
    scores = cross_val_score(stacking, X, y, cv=2, scoring="neg_root_mean_squared_error")
    assert np.isfinite(scores).all()


def test_predict_robust_to_unseen_and_extreme_rows(synthetic_train, synthetic_test, tmp_path):
    X = synthetic_train
    y_log = np.log1p(X["SalePrice"].to_numpy(dtype=float))
    pipeline = make_champion_pipeline(
        "hist_gradient_boosting",
        {"max_iter": 60},
        seed=0,
        n_jobs=1,
    )
    pipeline.fit(X, y_log)
    bundle = {"model": pipeline, "conformal_qhat_log": 0.15}
    artifact = tmp_path / "model.joblib"
    joblib.dump(bundle, artifact)

    loaded = load_bundle(artifact)
    edge = synthetic_test.copy()
    edge.loc[edge.index[2], "GrLivArea"] = 99999  # extreme numeric
    edge.loc[edge.index[3], "LotFrontage"] = np.nan  # all-NaN group member
    edge.loc[edge.index[3], "Neighborhood"] = "Nowhere"
    out = predict_dataframe(loaded, edge)
    assert (out["Id"].values == edge["Id"].values).all()  # order preserved
    assert np.isfinite(out["SalePrice"]).all() and (out["SalePrice"] >= 0).all()
    assert not out.isna().any().any()
    assert (out["SalePrice_lower"] <= out["SalePrice"]).all()
    assert (out["SalePrice"] <= out["SalePrice_upper"]).all()


def test_determinism_same_seed_same_predictions(synthetic_train):
    X = synthetic_train.iloc[:120]
    y_log = np.log1p(X["SalePrice"].to_numpy(dtype=float))
    preds = []
    for _ in range(2):
        pipe = make_champion_pipeline("hist_gradient_boosting", {"max_iter": 80}, seed=42, n_jobs=1)
        pipe.fit(X, y_log)
        preds.append(dollar_predictions(pipe.predict(X.iloc[:10])))
    assert np.max(np.abs(preds[0] - preds[1])) == 0.0
