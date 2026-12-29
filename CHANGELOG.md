# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.0.0] — 2026-12-29

Complete rebuild of the original single-notebook prototype into a
production-shaped, leakage-free ML package.

### Added
- Installable `house_price` package under `src/` (config, data contract,
  row-wise features, semantic imputation, ordinal mapping, model registry,
  stacking, evaluation, explainability, train/predict CLIs).
- Frozen evaluation protocol: 80% development set for tuning/selection,
  untouched 20% hold-out judged once; Repeated 3×5-fold CV on Dev.
- Ablation suite E1–E10 writing machine-readable `reports/metrics_cv.csv`.
- Conformal 90% prediction intervals calibrated on Dev OOF residuals and
  validated on the untouched hold-out.
- Executed notebooks (EDA + results), academic report
  (`reports/report.pdf`), model card, Streamlit demo app.
- Tests incl. the R1 perturbation-invariance (anti-leakage) test; GitHub
  Actions CI (lint + tests on Python 3.11–3.13); Dockerfile.

### Fixed (vs. the original notebook reviewed 2026-12-29)
- F-01 preprocessing fitted on train+test before CV → everything fitted
  inside training folds via sklearn Pipelines.
- F-02 dead outlier condition on the log scale → raw-scale rule, training
  folds only, decided by ablation E3.
- F-04 magic blend weights / training-RMSLE → stacking weights learned
  from OOF predictions and judged by outer CV; otherwise simpler model.
- F-05 unscaled KernelRidge → kernel branch behind PowerTransformer +
  RobustScaler.
- F-06 3000 fixed trees, no budget → tuner-selected `n_estimators`
  (capped), runtime logged per stage.
- F-08 silent NaN on unseen categories → explicit UNKNOWN code, schema
  validation, no silent failures.
- F-14 reproducibility → seeded, pinned lockfile, data SHA-256 contract,
  versions + config recorded in `artifacts/metadata.json`.

### Removed
- The monolithic 46-cell notebook as the only artifact (its sound ideas —
  semantic imputation, ordinal maps, domain features, log target — are
  preserved inside the package; see `reports/report.pdf` §2).
