# House Price Prediction

An end-to-end regression pipeline for predicting residential home sale prices using regularized linear models, gradient boosting, and a stacked ensemble.

## Overview

This project implements a complete machine learning workflow for a tabular regression problem, covering exploratory data analysis, missing value imputation, feature engineering, categorical encoding, skewness correction, and model stacking. The pipeline is designed to be modular, reproducible, and easily extensible to similar structured regression tasks.

## Pipeline

1. **Data Loading** — initial inspection of training and test sets
2. **Target Analysis** — distribution analysis and log transformation of the target variable
3. **Exploratory Data Analysis** — correlation analysis and feature relationships
4. **Outlier Removal** — filtering of extreme, non-representative observations
5. **Missing Value Imputation** — domain-informed imputation strategy per feature type
6. **Feature Engineering** — derived features capturing total area, property age, and amenity indicators
7. **Categorical Encoding** — ordinal mapping for ranked features, one-hot encoding for nominal features
8. **Skewness Correction** — Box-Cox transformation of skewed numeric features
9. **Model Training** — cross-validated evaluation of multiple regression algorithms
10. **Stacked Ensemble** — meta-model trained on out-of-fold base model predictions
11. **Final Blend** — weighted combination of the stacked model with gradient boosting models

## Models

- Lasso Regression
- Elastic Net
- Ridge Regression
- Kernel Ridge Regression
- Gradient Boosting Regressor
- XGBoost
- LightGBM
- Stacked ensemble (meta-model: Lasso)

## Project Structure

```
.
├── house_price_prediction.ipynb   # Full analysis and modeling pipeline
├── train.csv                      # Training data (not included)
├── test.csv                       # Test data (not included)
└── README.md
```

## Requirements

```
numpy
pandas
matplotlib
seaborn
scipy
scikit-learn
xgboost
lightgbm
```

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Usage

1. Place `train.csv` and `test.csv` in the project root.
2. Open `house_price_prediction.ipynb` in Jupyter.
3. Run all cells sequentially to reproduce the full pipeline.
4. A `submission.csv` file is generated at the end containing the final predictions.

## Methodology Notes

- The target variable is log-transformed to correct right-skew and stabilize variance.
- Missing values are imputed based on feature semantics rather than blanket statistical fill, distinguishing between "absent" categorical states, zero-fill numerics, and neighborhood-grouped medians.
- Engineered features such as total living area, total bathrooms, and property age are added to capture signal not directly present in raw columns.
- Highly skewed numeric features undergo a Box-Cox transformation to reduce the influence of extreme values on regularized linear models.
- Model performance is evaluated using 5-fold cross-validated RMSE on the log-transformed target.
- The final prediction blends a stacked ensemble of linear and kernel models with gradient-boosted tree models to balance linear and non-linear signal.

## License

This project is released under the MIT License.
