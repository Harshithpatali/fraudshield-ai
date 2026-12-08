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

The modelling workflow is separate from data acquisition and reads only the validated Parquet objects from private R2.

- Run **Actions → FraudShield model training and evaluation → Run workflow**.
- The primary split is chronological by `TransactionDT`: 70% training window, 15% calibration window, 15% final holdout. The training window is internally divided for early stopping, so the calibration and final holdout do not control tree selection.
- A separate 80/20 stratified LightGBM diagnostic is reported for comparison only; it is not used to choose the champion because random splitting mixes earlier and later transactions.
- Models: LightGBM, XGBoost and CatBoost, with bounded CPU thread usage.
- Feature controls: left-join identity fields by TransactionID, drop columns with at least 99.5% missingness, derive relative-time fields, and exclude TransactionID from model inputs. No target-derived or future aggregate features are created.
- Calibration: isotonic regression fitted only on the chronological calibration window.
- Evaluation: ROC-AUC, average precision (PR-AUC), precision, recall, Brier score, log loss, confusion matrix and cost-weighted error.
- Threshold: selected on the calibration window using configurable false-positive and false-negative costs. Defaults (1 and 10) are illustrative relative units, not claims about a real issuer's economics.
- Outputs: model bundles and a JSON evaluation report are uploaded to `models/ieee-cis/<run-id>/` in private R2. No trained model or competition data is committed to Git.

The competition test file is deliberately not scored in this milestone: a shared, train/test feature builder and inference parity checks must be completed before generating predictions.

## Current status

- [x] Private R2 bucket provisioned
- [x] Authorized Kaggle download and full source validation completed
- [x] Four raw CSVs and four ZSTD Parquet files uploaded and verified in private R2
- [x] Manifest and validation report published to private R2
- [x] Chronological modelling workflow and stratified diagnostic added
- [ ] Execute model training and inspect measured results
- [ ] Build and validate shared train/test inference feature generation

## Dataset

IEEE-CIS Fraud Detection: https://www.kaggle.com/competitions/ieee-fraud-detection

Do not redistribute the competition dataset or publish it in this repository.
