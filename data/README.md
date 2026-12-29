# Data — Ames Housing (Kaggle)

**Official source (free Kaggle account required):**
<https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data>
(Dataset originally compiled by Dean De Cock (2011), *Ames, Iowa: Alternative
to the Boston Housing Data*, Journal of Statistics Education 19(3).)

Place the two competition files here:

```
data/train.csv   1460 rows x 81 cols (Id 1-1460, incl. SalePrice)
data/test.csv    1459 rows x 80 cols (Id 1461-2919, no SalePrice)
data/train.csv   SHA-256 1e18addf81e5e4d347cc17ee6075bbe4a42b7fa26b9e5b063e8f692a5f929d41
data/test.csv    SHA-256 8fdd3d829d4d986b58f845c9553b225e67dd8383624d90fb6ca1d4bed5798c1e
```

The CSVs are **not committed to git** (`.gitignore`): Kaggle's competition
rules govern redistribution, and the repository must stay usable by anyone
with their own Kaggle download. `python scripts/download_data.py` fetches
the files (official Kaggle via `kagglehub` when credentials exist, otherwise
a public mirror of the identical files) and **verifies both SHA-256 pins
above before accepting them** — a mismatch is a hard error.

Descriptive fingerprint of `train.csv` (for sanity checks):
`SalePrice` mean $180,921 · median $163,000 · min $34,900 · max $755,000 ·
sales years 2006–2010.
