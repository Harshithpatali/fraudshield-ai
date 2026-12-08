# FraudShield AI — IEEE-CIS Fraud Detection

A reproducible fraud-detection research and engineering project built around the IEEE-CIS Fraud Detection competition dataset.

## Data governance

- Dataset files are obtained by the repository owner from Kaggle under the competition's terms.
- Do not commit raw or processed competition data, credentials, or private model artifacts to Git.
- Raw and processed data belong in the private Cloudflare R2 bucket `fraudshield-ieee-cis`.
- GitHub Actions should transfer data and run validation; model results must be measured and reported, never fabricated.

## Architecture

```text
Kaggle (owner-authorized download)
        |
        v
GitHub Actions (secure acquisition + validation)
        |
        v
Cloudflare R2: raw/ -> processed/ -> features/ -> models/ -> reports/
        |
        v
Leakage-safe training and evaluation (later milestone)
```

## R2 layout

```text
raw/ieee-cis/
processed/ieee-cis/
features/
models/
predictions/
reports/
manifests/
```

## GitHub Actions secrets

R2 connectivity workflow expects:

- `R2_ACCOUNT_ID`
- `R2_ACCESS_KEY_ID`
- `R2_SECRET_ACCESS_KEY`
- `R2_BUCKET_NAME`
- `R2_ENDPOINT`
- `R2_REGION`

The bucket should remain private. Use a bucket-scoped R2 token with only the required object permissions.

## Current status

- [x] Private R2 bucket provisioned
- [x] Initial repository scaffold
- [ ] Verify GitHub Actions → R2 connectivity
- [ ] Configure Kaggle API credentials for authorized download
- [ ] Validate source files and publish a data manifest
- [ ] Convert validated data to Parquet in R2
- [ ] Build leakage-safe model baselines and evaluation

## Dataset

IEEE-CIS Fraud Detection: https://www.kaggle.com/competitions/ieee-fraud-detection

Do not redistribute the competition dataset or publish it in this repository.
