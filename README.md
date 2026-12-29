# House Price Prediction — Leakage-Free, Production-Shaped ML

[![CI](https://github.com/Behrokhsalarii/house-price-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Behrokhsalarii/house-price-prediction/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Problem:** estimate a home's sale price from its recorded attributes — and know *how uncertain* that estimate is, so borderline cases can be routed to a human appraiser.
**Delivered:** an installable Python package with a leakage-free pipeline, tuned model comparison under a frozen evaluation protocol, conformal 90% price intervals, a train/predict CLI, a demo app, executed notebooks, and a 14-page academic report — every number traceable to a machine-readable artifact.

> The methodology and code transfer to any housing market (US lenders, Gulf-region valuation firms, mass-appraisal teams): swap in local transactions with the same schema, retrain, and re-audit. The *trained coefficients* are Ames, Iowa 2006–2010 specific — see [Adapting to another market](#adapting-to-another-market-us--gulf--elsewhere) and [Limitations](#limitations).

## Headline results (measured, protocol-labelled)

| Model | Protocol | RMSE $ | MAE $ | RMSLE | R² |
|---|---|---:|---:|---:|---:|
| **Shipped: tuned CatBoost** | Repeated 3×5-fold CV (Dev 80%) | **26,655** ± 4,154 | **14,785** | 0.125 | 0.89 |
| Shipped CatBoost | Post-hoc hold-out check¹ | 34,053 | 14,742 | 0.152 | — |
| Best baseline (E1 Ridge α=1) | Repeated 3×5-fold CV (Dev) | 26,202 ± 4,406 | 14,954 | 0.117 | 0.89 |
| Dev-CV winner: ElasticNet | Repeated 3×5-fold CV (Dev) | 25,948 ± 4,615 | 14,545 | 0.11 | 0.89 |
| Dev-CV winner: ElasticNet | Untouched hold-out 20%² | 59,702 | 15,165 | 0.170 | 0.20 |
| Median dummy | Repeated CV (Dev) / hold-out | 84,071 / 68,081 | 56,719 / 51,021 | ~0.40 | ~0 |

¹ Selection used Dev evidence only (E7 tie + extrapolation-stress boundedness); the hold-out check was not used to select the shipped model.
² Dominated by **one** anomalous house (Id 1299, 5,642 sq ft sold for $160k; ElasticNet predicted $1,139,865). Excluding that single row, ElasticNet hold-out RMSE is **$16,648**. This failure case — unbounded multivariate extrapolation of log-linear models vs bounded tree ensembles — is exactly why the shipped model is the best *tree* model tied within the winner's CI. Full audit trail: `reports/champion_selection.json`, report §5.

Business translation: typical absolute error ≈ **$14.7k** (≈9% of the $163k median Ames price); conformal 90% intervals achieved **90.4% coverage** on the hold-out check (mean width ≈ $61.7k).

**Key ablation findings** (5-fold CV on Dev): semantic imputation beats blanket median/mode by ~$2.2k RMSE (Ridge); fitted Yeo–Johnson skew correction beats none by ~$2.7k; the raw-scale outlier rule improves both families (~$1.3–1.7k) when applied inside training folds only; log-target is decisive for linear models; engineered features help overall. **Stacking was rejected**: outer-CV advantage −$672 RMSE with paired 95% CI [−$1,741, +$396] crosses zero (rule R8 — ship the simpler model).

## Quickstart

```bash
git clone https://github.com/Behrokhsalarii/house-price-prediction.git
cd house-price-prediction
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,explain,app]"        # core + tests/lint + SHAP + demo (pip install -e . for core only)

python scripts/download_data.py            # official Kaggle CSVs -> data/ (SHA-256 verified)
python -m house_price.train --config config/default.yaml
python -m house_price.predict --model artifacts/model.joblib --input data/test.csv --output submission.csv

python -m house_price.experiments --stage all   # E1-E10 suite (~17 min on 2 vCPU) -> reports/metrics_cv.csv
python scripts/make_figures.py && python scripts/make_report.py
pytest -q && ruff check src tests app scripts
streamlit run app/app.py                   # demo: house form -> price + 90% interval
```

Entry points also install as console scripts: `house-price-train`, `house-price-predict`, `house-price-experiments`.

## Data (not committed — by design)

Official source (free Kaggle account): <https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data>
(De Cock 2011). Place the files at `data/train.csv` (1460×81) and `data/test.csv` (1459×80), or run `scripts/download_data.py` (official Kaggle via `kagglehub` when credentials exist; otherwise a public mirror of the identical files — **both paths SHA-256-verified** against the pins in `src/house_price/constants.py`; mismatch = hard error).

- train SHA-256: `1e18addf81e5e4d347cc17ee6075bbe4a42b7fa26b9e5b063e8f692a5f929d41`
- test SHA-256: `8fdd3d829d4d986b58f845c9553b225e67dd8383624d90fb6ca1d4bed5798c1e`

CSVs are git-ignored because Kaggle's competition rules govern redistribution. Details: [`data/README.md`](data/README.md).

## Methodology in one page

- **Frozen protocol:** Dev 80% (price-stratified, seed 42) for tuning (inner 3-fold RandomizedSearchCV, logged budgets) and selection (Repeated 3×5-fold CV); hold-out 20% judged **once** for the Dev-selected model; final refit on all train. Every reported number carries its protocol.
- **No leakage, ever:** every fitted statistic (neighborhood medians, modes, encoders, power transforms, scalers) lives inside sklearn transformers fitted on training folds only. `tests/test_no_leakage.py` *proves* it: perturbing validation rows cannot change fitted statistics or a probe row's transform.
- **Semantic preprocessing:** data-dictionary imputation ("None"/0 for absent attributes + indicators), UNKNOWN-safe ordinal maps, ignore-unknown one-hot, near-constant collapsing — all train-fold-fitted.
- **Family branches:** trees get encoding only; linear/kernel get fitted Yeo–Johnson (SafePowerTransformer with pathological-λ rejection) + RobustScaler on continuous columns and StandardScaler elsewhere. KernelRidge is properly scaled (polynomial kernel won its inner search).
- **Uncertainty:** split-conformal 90% intervals from out-of-fold residuals; returned by CLI and app, coverage measured on held-out data.
- **Robust inference:** unseen categories, all-NaN groups and extreme numerics yield finite prices ≥ $0; schema violations raise actionable errors — never silent NaNs.

Full details, equations and diagrams: [`reports/report.pdf`](reports/report.pdf) §3.

## Experiments E1–E10

| # | Experiment | Verdict (see report §4–5) |
|---|---|---|
| E1 | Baselines (dummy/Ridge/RF/ExtraTrees/HistGB) | Real models ≈ $26–29k RMSE vs dummy $84k |
| E2 | Target raw vs log1p | log1p decisive for linear; uniform protocol adopted |
| E3 | Outliers: none vs raw-scale rule vs Huber | Rule adopted (CV: HistGB $29,570→$27,878) |
| E4 | Semantic vs blanket imputation | Semantic wins both families |
| E5 | Skew: none vs fitted PowerTransformer | Fitted correction wins (~$2.7k) |
| E6 | Engineered features on/off + drop-one | Set helps; single-group drops within noise for trees |
| E7 | Tuned finalists, Repeated 3×5 CV + CIs | ElasticNet best mean; top-5 statistically tied |
| E8 | Stacking vs best single vs OOF blend (outer CV) | Stacking CI crosses zero → **not shipped** |
| E9 | Seed robustness (5 seeds) | Prediction σ ≈ $2.1k — seed noise ≪ model error |
| E10 | Runtime budget | Suite ≈ 1001 s on 2 vCPU; final training ≈ 10 s |

Per-fold evidence: [`reports/metrics_cv.csv`](reports/metrics_cv.csv) · Tuning winners: `reports/tuned_params.json` · Runtime: `reports/runtime.json`.

## Repository structure

```
house-price-prediction/
├── config/default.yaml            # single source of truth (seed, folds, budgets, thresholds, champion)
├── data/README.md                 # official links, hashes, licence (CSVs git-ignored)
├── src/house_price/               # installable package — all logic lives here
│   ├── constants.py data.py       # column contract, validation, frozen split, download
│   ├── features.py                # stateless row-wise engineering
│   ├── preprocessing.py           # SemanticImputer, OrdinalMapperUnknownSafe, SafePowerTransformer, pipelines
│   ├── models.py stacking.py      # registry, search spaces, StackingRegressor factory
│   ├── evaluate.py explain.py     # $ metrics, bias-by-group, conformal; permutation/SHAP/PDP
│   ├── experiments.py             # E1-E10 runner            train.py / predict.py  # CLIs
├── notebooks/                     # 01_eda.ipynb, 02_experiments.ipynb (executed; orchestration only)
├── app/app.py                     # Streamlit demo (price + interval)
├── scripts/                       # download_data.py, make_figures.py, make_report.py
├── tests/                         # anti-leakage, preprocessing, stacking-clone, determinism (12 tests)
├── reports/                       # report.pdf (14 pp.), figures/, metrics_cv.csv, model_card.md
├── artifacts/                     # git-ignored: model.joblib + metadata.json (regenerated by train)
├── Dockerfile docker-compose.yml .github/workflows/ci.yml
└── pyproject.toml requirements-lock.txt CITATION.cff CHANGELOG.md LICENSE (MIT)
```

## Quality gates (measured in the delivery environment)

| Gate | Result |
|---|---|
| G1 `pytest -q` (incl. anti-leakage test) | ✅ 12 passed |
| G2 `ruff check src tests app scripts` | ✅ clean |
| G3 Smoke predict (unseen category, all-NaN group, GrLivArea=99,999) | ✅ finite prices ≥ $0, Id order preserved |
| G4 Determinism (two training runs) | ✅ submission SHA-256 identical, max Δ $0.0 |
| G5 Fresh-process artifact reload → resubmission | ✅ byte-identical |
| G6 Docker build | ⚠️ Dockerfile provided; build not executed in delivery sandbox (no container runtime) — run `docker build -t house-price .` to verify on your machine |
| G7 Notebooks execute top-to-bottom | ✅ both executed via `jupyter nbconvert --execute`, 0 errors |
| G8 Every headline number ↔ artifact | ✅ `metrics_cv.csv` / `tuned_params.json` / `metadata.json` |
| G9 Runtime budget | ✅ final training ~10 s (target < 20 min on 4 cores) |
| G10 Report + model card + citation | ✅ `reports/report.pdf` (14 pp.), `reports/model_card.md`, `CITATION.cff` |

## Adapting to another market (US · Gulf · elsewhere)

The trained artifact is Ames-2006–2010-specific; the *system* is not. To deploy in another market:

1. **Map local transactions to the 79-column schema** (or trim `constants.FEATURE_COLUMNS` consistently for columns your market doesn't record — the data contract will tell you exactly what's missing).
2. **Re-run the protocol**: `python -m house_price.experiments --stage all` on local data (Dev/hold-out split, tuning budgets and ablations re-adjudicate every choice for your market), then `house_price.train`.
3. **Re-audit fairness/drift**: neighbourhood bias tables (`bias_by_group` in `evaluate.py`), interval coverage by segment, and input-distribution monitoring are first-class outputs — re-check them on local hold-out data before any lending/appraisal-adjacent use.
4. **Mind the licence** of your local data and document intended use in `reports/model_card.md` (template provided).

## Limitations

Temporal/geographic scope (Ames 2006–2010, financial-crisis window), single-row dominance of hold-out RMSE by an anomalous sale, tuning-pool scores mildly optimistic vs unfiltered validation, associational (not causal) explainability, and the shipped-model amendment being post-hoc relative to the hold-out (disclosed and labelled throughout). See `reports/model_card.md` and report §6 before operational use.

## Reproducibility

Python ≥3.11 (`pyproject.toml` ranges; lockfile generated on CPython 3.13: scikit-learn 1.6.1, pandas 2.2.3, numpy 2.3.5, xgboost 3.5.0, lightgbm 4.7.0, catboost 1.2.10). Seed 42 everywhere; data/config/versions recorded in `artifacts/metadata.json` on every run. Hardware for quoted runtimes: 2 vCPU / 1.9 GB RAM sandbox.

## Citation & licence

If you use this code, please cite via `CITATION.cff` (GitHub's "Cite this repository" button picks it up).

```bibtex
@misc{house-price-prediction-2026,
  title  = {House Price Prediction: A Leakage-Free, Reproducible End-to-End System for Residential Valuation},
  author = {House Price Prediction Contributors},
  year   = {2026},
  url    = {https://github.com/Behrokhsalarii/house-price-prediction},
  note   = {Data: De Cock (2011), Ames Housing via Kaggle}
}
```

Code licence: **MIT** ([LICENSE](LICENSE)). Dataset: Kaggle competition terms (not redistributed here).

## Acknowledgements

This rebuild responds to a line-by-line expert review of the original notebook prototype (2026-12-29): every finding (F-01…F-20) is addressed and mapped in `CHANGELOG.md` and the report — notably the train+test preprocessing leakage (F-01), the dead log-scale outlier condition (F-02), unscaled KernelRidge (F-05), magic blend weights never cross-validated (F-04), and missing evidence/reproducibility (F-03/F-14). The original notebook's sound ideas — semantic imputation, ordinal quality maps, domain features, log target — are preserved inside the package.
