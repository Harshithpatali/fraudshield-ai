# FraudShield AI — IEEE-CIS Fraud Detection

A reproducible fraud-detection research and engineering project built around the IEEE-CIS Fraud Detection competition dataset.

## Data governance

- Dataset files are obtained by the repository owner from Kaggle under the competition's terms.
- Do not commit raw or processed competition data, credentials, or private model artifacts to Git.
- Raw and processed data belong in the private Cloudflare R2 bucket `fraudshield-ieee-cis`.
- GitHub Actions transfers data and runs full-file validation; model results must be measured and reported, never fabricated.

## Data pipeline

```text
Kaggle competition download (authorized credentials)
        |
        v
GitHub Actions (download + archive checks)
        |
        v
Full CSV validation (schema, row counts, IDs, target, checksums)
        |
        v
Cloudflare R2: raw/ieee-cis/
        |
        v
DuckDB conversion to ZSTD Parquet + parity checks
        |
        v
Cloudflare R2: processed/ieee-cis/
        |
        +--> manifests/ieee-cis/<run-id>/manifest.json
        +--> reports/ieee-cis/<run-id>/validation_report.json
```

## R2 object layout

```text
raw/ieee-cis/
processed/ieee-cis/
manifests/ieee-cis/<run-id>/
reports/ieee-cis/<run-id>/
features/
models/
predictions/
```

## Required GitHub Actions secrets

Add these under **Settings → Secrets and variables → Actions → New repository secret**.

Kaggle (preferred current authentication):
- `KAGGLE_API_TOKEN` — create this at https://www.kaggle.com/settings/api using **Generate New Token**.

Legacy alternative (only if using Kaggle's **Create Legacy API Key**):
- `KAGGLE_USERNAME`
- `KAGGLE_KEY`

Important: a modern token beginning with `KGAT_` belongs in `KAGGLE_API_TOKEN`, not `KAGGLE_KEY`. The workflow supports either the modern token or the complete legacy username/key pair.

Cloudflare R2:
- `R2_ACCOUNT_ID`
- `R2_ACCESS_KEY_ID`
- `R2_SECRET_ACCESS_KEY`
- `R2_BUCKET_NAME` (value: `fraudshield-ieee-cis`)
- `R2_ENDPOINT` (value: `https://<ACCOUNT_ID>.r2.cloudflarestorage.com`)
- `R2_REGION` (value: `auto`)

Never commit credentials or paste them into logs. Keep the R2 bucket private and use a bucket-scoped token with the minimum required object permissions.

## Run the pipeline

1. Accept the competition rules and confirm your Kaggle account can access the data: https://www.kaggle.com/competitions/ieee-fraud-detection
2. Add `KAGGLE_API_TOKEN` (recommended) or both legacy Kaggle secrets, and verify the six R2 secrets are present.
3. Open **Actions → IEEE-CIS download, validate, Parquet and R2 → Run workflow**.
4. Review the run summary and the JSON manifest/report written to R2.

The workflow checks all four expected CSVs, scans their full contents, validates required columns and unique non-null transaction IDs, checks identity-to-transaction relationships and train/test ID separation, and verifies Parquet row/column parity. It uploads source CSVs only after source validation succeeds. Uploads are checked with R2 object metadata requests.

## Fraud modelling pipeline

The modelling workflow reads validated Parquet from private R2 and uses a strict chronological protocol:

- 70% earliest transactions for model fitting, with the last 10% of that training window reserved for early stopping.
- 15% next transactions for model selection, probability calibration and threshold selection.
- 15% latest transactions held untouched until a single selected champion is frozen.
- LightGBM, XGBoost and CatBoost are compared using **validation PR-AUC only**. The highest validation PR-AUC determines the champion.
- Isotonic calibration and cost-based threshold selection use validation predictions only. The false-positive and false-negative costs are configurable illustrative relative units.
- The final holdout is scored once by the frozen champion. It is not used to choose a model, calibration method or threshold.
- Final diagnostics include ROC-AUC, PR-AUC, precision, recall, Brier score, log loss, confusion matrix, expected cost, reliability curves and precision at fixed alert volumes (0.5%, 1%, 2%, 5%).
- The run publishes only the champion bundle, JSON report, reliability-bin data, reliability plot and test-scoring status to a new run-specific prefix under `models/ieee-cis/<run-id>/`. Previous run artifacts are retained for reproducibility; do not overwrite historical runs.

Run **Actions → FraudShield model training and evaluation → Run workflow**. The workflow now builds train and test features through the same code, learns categorical vocabularies from training data only, checks feature names/order/count and transaction-ID separation, then scores the unlabeled competition test set with the validation-fitted calibrator. Predictions are saved privately as `predictions/ieee-cis/<run-id>/competition_predictions.parquet`; no test labels or performance metrics are claimed.

## Current status

- [x] Private R2 bucket provisioned
- [x] Authorized Kaggle download and full source validation completed
- [x] Four raw CSVs and four ZSTD Parquet files uploaded and verified in private R2
- [x] Manifest and validation report published to private R2
- [x] Validation-only champion selection and frozen-threshold workflow implemented
- [ ] Run corrected final-holdout evaluation and inspect reliability/cost diagnostics
- [x] Shared train/test feature builder with train-fitted categorical vocabularies and ordered feature parity checks implemented
- [ ] Run the new shared-feature training workflow and verify private competition test predictions

## Dataset

IEEE-CIS Fraud Detection: https://www.kaggle.com/competitions/ieee-fraud-detection

Do not redistribute the competition dataset or publish it in this repository.
