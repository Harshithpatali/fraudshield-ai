"""Score IEEE-CIS competition test data using the validated shared feature builder."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import boto3
import duckdb
import joblib
import pandas as pd

from features import build_train_test_features

BUCKET = os.environ["R2_BUCKET_NAME"]
ENDPOINT = os.environ["R2_ENDPOINT"]
REGION = os.environ.get("R2_REGION", "auto")
PREFIX = os.environ.get("MODEL_PREFIX", "ieee-cis")
RUN_ID = os.environ["GITHUB_RUN_ID"]
WORK = Path(os.environ.get("WORK_DIR", "work/modeling"))
THREADS = int(os.environ.get("MODEL_THREADS", "2"))


def main():
    client = boto3.client(
        "s3", endpoint_url=ENDPOINT,
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name=REGION,
    )
    paths = {}
    for name in ("train_transaction.parquet", "train_identity.parquet",
                 "test_transaction.parquet", "test_identity.parquet"):
        local = WORK / name
        if not local.is_file():
            key = f"processed/{PREFIX}/{name}"
            client.download_file(BUCKET, key, str(local))
        paths[name] = local

    X_train, y, _, train_ids, X_test, test_ids, _ = build_train_test_features(
        paths["train_transaction.parquet"], paths["train_identity.parquet"],
        paths["test_transaction.parquet"], paths["test_identity.parquet"],
        WORK / "scoring_features", threads=THREADS,
    )
    bundle_path = WORK / "champion.joblib"
    if not bundle_path.is_file():
        raise FileNotFoundError("Champion bundle missing; training must complete before scoring")
    bundle = joblib.load(bundle_path)
    expected = list(bundle["feature_columns"])
    actual = list(X_test.columns)
    if actual != expected:
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise ValueError(
            f"Feature parity failed: expected={len(expected)}, actual={len(actual)}, "
            f"missing={missing[:20]}, extra={extra[:20]}"
        )
    if len(X_train.columns) != len(X_test.columns):
        raise ValueError("Train/test feature count mismatch")
    if not set(train_ids).isdisjoint(set(test_ids)):
        raise ValueError("Train/test TransactionID overlap")
    model = bundle["model"]
    calibrator = bundle["calibrator"]
    raw = model.predict_proba(X_test)[:, 1]
    probabilities = calibrator.predict(raw)
    if not ((probabilities >= 0).all() and (probabilities <= 1).all()):
        raise ValueError("Predicted probabilities outside [0, 1]")
    result = pd.DataFrame({
        "TransactionID": test_ids,
        "isFraud": probabilities.astype("float64"),
    })
    if result["TransactionID"].isna().any() or result["TransactionID"].duplicated().any():
        raise ValueError("Invalid or duplicate TransactionID in predictions")

    prediction_path = WORK / "competition_predictions.parquet"
    con = duckdb.connect()
    con.register("predictions", result)
    con.execute(
        "COPY predictions TO '" + prediction_path.as_posix() +
        "' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )
    con.close()
    feature_hash = hashlib.sha256("\n".join(actual).encode("utf-8")).hexdigest()
    report = {
        "status": "success",
        "run_id": RUN_ID,
        "model": bundle["model_name"],
        "test_rows": int(len(result)),
        "feature_count": len(actual),
        "feature_parity": "passed",
        "feature_order_sha256": feature_hash,
        "calibration": "validation-fitted isotonic regression",
        "decision_threshold": float(bundle["threshold"]),
        "probability_min": float(probabilities.min()),
        "probability_max": float(probabilities.max()),
        "probability_mean": float(probabilities.mean()),
        "prediction_schema": ["TransactionID", "isFraud"],
        "test_labels": "not available; no competition test performance metrics are claimed",
    }
    report_path = WORK / "test_scoring_status.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    prefix = f"predictions/{PREFIX}/{RUN_ID}"
    for local in (prediction_path, report_path):
        key = f"{prefix}/{local.name}"
        client.upload_file(str(local), BUCKET, key)
        client.head_object(Bucket=BUCKET, Key=key)
        print(f"Uploaded and verified private artifact: {key}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
