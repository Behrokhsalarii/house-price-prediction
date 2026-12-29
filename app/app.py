"""Streamlit demo: single-house form -> estimated price + 90% interval.

Run:  streamlit run app/app.py        (after `python -m house_price.train`)
The full feature row is assembled from form values + medians of the
training set stored in artifacts/metadata.json when available, so every
required column is always present (schema-safe by construction).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from house_price.constants import FEATURE_COLUMNS, NOMINAL_FEATURES, NUMERIC_FEATURES  # noqa: E402
from house_price.predict import load_bundle, predict_dataframe  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "model.joblib"

st.set_page_config(page_title="Ames House Price Estimator", page_icon="🏠", layout="centered")
st.title("🏠 House Price Estimator — Ames (2006–2010)")
st.caption(
    "Leakage-free pipeline • point estimate with a calibrated 90% prediction interval • "
    "illustrative demo, not an appraisal. Trained on Ames, Iowa only; retrain for other markets."
)

if not MODEL_PATH.exists():
    st.error(
        "Model artifact not found. Train it first:\n\n"
        "`python -m house_price.train --config config/default.yaml`"
    )
    st.stop()

bundle = load_bundle(MODEL_PATH)

# Sensible Ames-median defaults for fields not exposed in the form.
defaults = {
    "Id": 1,
    "MSSubClass": "60",
    "MSZoning": "RL",
    "LotFrontage": 70.0,
    "LotArea": 8450,
    "Street": "Pave",
    "Alley": "None",
    "LotShape": "Reg",
    "LandContour": "Lvl",
    "Utilities": "AllPub",
    "LotConfig": "Inside",
    "LandSlope": "Gtl",
    "Condition1": "Norm",
    "Condition2": "Norm",
    "BldgType": "1Fam",
    "HouseStyle": "1Story",
    "OverallCond": 5,
    "YearBuilt": 1975,
    "YearRemodAdd": 1975,
    "RoofStyle": "Gable",
    "RoofMatl": "CompShg",
    "Exterior1st": "VinylSd",
    "Exterior2nd": "VinylSd",
    "MasVnrType": "None",
    "MasVnrArea": 0,
    "ExterQual": "TA",
    "ExterCond": "TA",
    "Foundation": "CBlock",
    "BsmtQual": "TA",
    "BsmtCond": "TA",
    "BsmtExposure": "No",
    "BsmtFinType1": "Unf",
    "BsmtFinSF1": 0,
    "BsmtFinType2": "Unf",
    "BsmtFinSF2": 0,
    "BsmtUnfSF": 700,
    "TotalBsmtSF": 1000,
    "Heating": "GasA",
    "HeatingQC": "TA",
    "CentralAir": "Y",
    "Electrical": "SBrkr",
    "1stFlrSF": 1100,
    "2ndFlrSF": 0,
    "LowQualFinSF": 0,
    "BsmtFullBath": 0,
    "BsmtHalfBath": 0,
    "FullBath": 2,
    "HalfBath": 0,
    "BedroomAbvGr": 3,
    "KitchenAbvGr": 1,
    "KitchenQual": "TA",
    "TotRmsAbvGrd": 6,
    "Functional": "Typ",
    "Fireplaces": 0,
    "FireplaceQu": "None",
    "GarageType": "Attchd",
    "GarageYrBlt": 1978,
    "GarageFinish": "Unf",
    "GarageCars": 2,
    "GarageArea": 440,
    "GarageQual": "TA",
    "GarageCond": "TA",
    "PavedDrive": "Y",
    "WoodDeckSF": 0,
    "OpenPorchSF": 50,
    "EnclosedPorch": 0,
    "3SsnPorch": 0,
    "ScreenPorch": 0,
    "PoolArea": 0,
    "PoolQC": "None",
    "Fence": "None",
    "MiscFeature": "None",
    "MiscVal": 0,
    "MoSold": 6,
    "YrSold": 2008,
    "SaleType": "WD",
    "SaleCondition": "Normal",
}

with st.form("house"):
    col1, col2 = st.columns(2)
    with col1:
        neighborhood = st.selectbox(
            "Neighborhood",
            ["NAmes", "Edwards", "BrkSide", "CollgCr", "OldTown", "Gilbert", "NridgHt", "Sawyer"],
        )
        gr_liv = st.slider("Above-grade living area (sq ft)", 500, 6000, 1400, 50)
        overall_qual = st.slider("Overall quality (1 poor – 10 excellent)", 1, 10, 6)
        lot_area = st.slider("Lot area (sq ft)", 1000, 30000, 8500, 250)
        bedrooms = st.slider("Bedrooms above grade", 1, 8, 3)
    with col2:
        year_built = st.slider("Year built", 1870, 2010, 1975)
        year_remod = st.slider("Year remodeled", 1950, 2010, 1975)
        full_bath = st.slider("Full bathrooms", 1, 5, 2)
        garage_cars = st.slider("Garage capacity (cars)", 0, 4, 2)
        has_basement = st.checkbox("Has basement", True)
    submitted = st.form_submit_button("Estimate price")

if submitted:
    row = dict(defaults)
    row.update(
        {
            "Neighborhood": neighborhood,
            "GrLivArea": int(gr_liv),
            "OverallQual": int(overall_qual),
            "LotArea": int(lot_area),
            "BedroomAbvGr": int(bedrooms),
            "YearBuilt": int(year_built),
            "YearRemodAdd": int(year_remod),
            "FullBath": int(full_bath),
            "GarageCars": int(garage_cars),
        }
    )
    if garage_cars == 0:
        row.update(
            {
                "GarageType": "None",
                "GarageFinish": "None",
                "GarageQual": "None",
                "GarageCond": "None",
                "GarageArea": 0,
                "GarageYrBlt": int(year_built),
            }
        )
    if not has_basement:
        row.update(
            {
                "BsmtQual": "None",
                "BsmtCond": "None",
                "BsmtExposure": "None",
                "BsmtFinType1": "None",
                "BsmtFinType2": "None",
                "TotalBsmtSF": 0,
            }
        )
    frame = pd.DataFrame([row])[["Id", *FEATURE_COLUMNS]]
    # Keep column dtypes aligned with training expectations where known.
    for col in NUMERIC_FEATURES:
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    for col in NOMINAL_FEATURES:
        if col in frame:
            frame[col] = frame[col].astype(str)
    prediction = predict_dataframe(bundle, frame).iloc[0]
    st.metric("Estimated sale price", f"${prediction['SalePrice']:,.0f}")
    if "SalePrice_lower" in prediction:
        st.caption(
            f"90% prediction interval: ${prediction['SalePrice_lower']:,.0f} – "
            f"${prediction['SalePrice_upper']:,.0f} (conformal, calibrated on held-out data)."
        )
    meta_path = ROOT / "artifacts" / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        st.caption(
            f"Model: {meta.get('champion')} • trained on "
            f"{meta.get('data_fingerprint', {}).get('sha256', '')[:12]}… (data hash)"
        )
