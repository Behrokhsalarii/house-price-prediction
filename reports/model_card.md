# Model Card — house-price-prediction v1.0.0

**Model:** Tuned CatBoostRegressor (iterations=800, depth=4, learning_rate=0.03,
l2_leaf_reg=3.0) inside a leakage-free sklearn Pipeline (row-wise features →
semantic imputation → ordinal/one-hot encoding), fitted on `log1p(SalePrice)`
for all 1,458 usable training rows (2 rule outliers excluded from the
training pool only). Artifact: `artifacts/model.joblib` (pipeline + conformal
quantile, q̂ = 0.1688 on the log scale, α = 0.10).

## Intended use
Decision support for residential price estimation **in Ames, Iowa-like
markets circa 2006–2010**: e.g. triage of appraisal workloads, listing-price
sanity checks, and portfolio what-if analysis — always with the returned
90% prediction interval and human review for high-value or unusual homes.

## Out of scope / not permitted
- Automated lending, insurance underwriting or tax assessment decisions.
- Markets, periods or property types unlike Ames 2006–2010 (see Limitations).
- Houses with `GrLivArea > 4,000` sq ft: predictions there are extrapolations
  (the two such training houses sold anomalously cheap and are excluded from
  training; a tree model still returns a bounded but uncertain estimate).

## Performance (every number with its protocol)
| Estimate | RMSE $ | MAE $ | RMSLE | Protocol |
|---|---:|---:|---:|---|
| Shipped CatBoost | 26,655 ± 4,154 (CI) | 14,785 | 0.125 | Repeated 3×5-fold CV on Dev 80% (E7) |
| Shipped CatBoost | 34,053 | 14,742 | 0.152 | Post-hoc hold-out check (selection used Dev only; §5 of report) |
| Dev-selected ElasticNet | 59,702 | 15,165 | 0.170 | Untouched hold-out (dominated by one anomalous row, Id 1299) |
| Median dummy | 68,081 | 51,021 | ~0.40 | Same hold-out rows |
| Final refit (full train) | 29,807 | 14,731 | 0.125 | 5-fold OOF on all train (metadata.json) |

90% conformal intervals (calibrated on Dev OOF residuals) achieved
**90.4% empirical coverage** on the post-hoc hold-out check for the shipped
model, mean width ≈ $61.7k on a median-price ≈ $163k home — wide because
Ames prices are genuinely uncertain, which is exactly why the interval,
not just the point estimate, is part of the product.

## Fairness & group bias (hold-out, shipped model)
- Cheapest price decile: mean signed error ≈ **+$19k** (regression to the
  mean overpredicts the very cheapest homes).
- Edwards neighborhood (n=17 in hold-out): mean signed error ≈ +$36k,
  MAE ≈ $44k — the worst large-group bias; small neighborhoods (n<10)
  have unreliable estimates and must not be over-interpreted.
- One decile's +$17.5k bias is a single anomalous house (Id 1299).

## Limitations & drift
- **Temporal:** trained on 2006–2010 sales (financial-crisis window).
  Prices, rates and codes have moved; retrain on recent local data before
  any operational use. Monitor input distributions (neighborhood mix,
  living-area distribution) for drift.
- **Geographic:** Ames, Iowa only. Neighborhood effects do not transfer.
- **Causal:** feature importances/SHAP are associational, not the causal
  effect of renovating or adding area.
- **Data licence:** Kaggle competition data; not redistributed in this repo.

## Reproduction
`python scripts/download_data.py` → `python -m house_price.train --config config/default.yaml`
→ `python -m house_price.predict --model artifacts/model.joblib --input data/test.csv --output submission.csv`
Versions, data SHA-256 and config are recorded in `artifacts/metadata.json` at train time.
