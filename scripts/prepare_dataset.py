"""Validate IEEE-CIS CSVs, convert to Parquet, and publish data + reports to private R2."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import boto3
import duckdb

EXPECTED = {
    "train_transaction.csv": {"required": ["TransactionID", "isFraud", "TransactionDT"], "target": True},
    "train_identity.csv": {"required": ["TransactionID"], "target": False},
    "test_transaction.csv": {"required": ["TransactionID", "TransactionDT"], "target": False},
    "test_identity.csv": {"required": ["TransactionID"], "target": False},
}
ROOT = Path(os.environ.get("DATA_DIR", "data/raw"))
OUT = Path(os.environ.get("OUTPUT_DIR", "work"))
RUN_ID = os.environ.get("GITHUB_RUN_ID", "local")
BUCKET = os.environ["R2_BUCKET_NAME"]
PREFIX = "ieee-cis"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    missing = [name for name in EXPECTED if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required IEEE-CIS files: {missing}")

    OUT.mkdir(parents=True, exist_ok=True)
    duckdb_tmp = OUT / "duckdb_tmp"
    duckdb_tmp.mkdir(parents=True, exist_ok=True)
    db_path = OUT / "validation.duckdb"
    con = duckdb.connect(str(db_path))
    con.execute("SET memory_limit='5GB'")
    con.execute("SET threads=2")
    temp_path = duckdb_tmp.as_posix().replace("'", "''")
    con.execute(f"SET temp_directory='{temp_path}'")

    report = {
        "dataset": "IEEE-CIS Fraud Detection",
        "run_id": RUN_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation_status": "running",
        "files": {},
        "checks": {},
    }

    # Validate each complete CSV, not just a sample.
    for filename, spec in EXPECTED.items():
        path = ROOT / filename
        source = str(path.resolve()).replace("'", "''")
        relation = f"read_csv_auto('{source}', header=true, sample_size=200000, ignore_errors=false)"
        schema_rows = con.execute(f"DESCRIBE SELECT * FROM {relation}").fetchall()
        columns = [row[0] for row in schema_rows]
        missing_columns = sorted(set(spec["required"]) - set(columns))
        if missing_columns:
            raise ValueError(f"{filename} missing columns: {missing_columns}")
        if len(columns) != len(set(columns)):
            raise ValueError(f"{filename} contains duplicate column names")

        row_count = con.execute(f"SELECT COUNT(*) FROM {relation}").fetchone()[0]
        if row_count <= 0:
            raise ValueError(f"{filename} is empty")

        id_stats = con.execute(
            f"SELECT COUNT(*) FILTER (WHERE TransactionID IS NULL), "
            f"COUNT(DISTINCT TransactionID) FROM {relation}"
        ).fetchone()
        null_ids, distinct_ids = map(int, id_stats)
        if null_ids or distinct_ids != row_count:
            raise ValueError(
                f"{filename} TransactionID integrity failed: rows={row_count}, "
                f"null_ids={null_ids}, distinct_ids={distinct_ids}"
            )

        entry = {
            "file": filename,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "row_count": int(row_count),
            "column_count": len(columns),
            "columns": [{"name": row[0], "type": row[1]} for row in schema_rows],
            "transaction_id_nulls": null_ids,
            "transaction_id_distinct": distinct_ids,
            "required_columns_present": True,
        }
        if spec["target"]:
            target_rows = con.execute(
                f"SELECT CAST(isFraud AS VARCHAR), COUNT(*) FROM {relation} "
                "GROUP BY 1 ORDER BY 1"
            ).fetchall()
            target_values = {str(value) for value, _ in target_rows}
            if not target_values.issubset({"0", "1"}):
                raise ValueError(f"Unexpected isFraud values: {sorted(target_values)}")
            entry["target_distribution"] = {
                str(value): int(count) for value, count in target_rows
            }
            if not {"0", "1"}.issubset(target_values):
                raise ValueError("Training target must contain both 0 and 1")
        report["files"][filename] = entry
        print(f"Validated {filename}: {row_count:,} rows, {len(columns)} columns")

    # Identity tables must not contain IDs absent from their matching transaction table.
    for identity, transaction in [
        ("train_identity.csv", "train_transaction.csv"),
        ("test_identity.csv", "test_transaction.csv"),
    ]:
        left = str((ROOT / identity).resolve()).replace("'", "''")
        right = str((ROOT / transaction).resolve()).replace("'", "''")
        orphan_count = con.execute(
            f"SELECT COUNT(*) FROM read_csv_auto('{left}', header=true, sample_size=200000) i "
            f"ANTI JOIN read_csv_auto('{right}', header=true, sample_size=200000) t "
            "USING (TransactionID)"
        ).fetchone()[0]
        if orphan_count:
            raise ValueError(f"{identity} has {orphan_count} IDs absent from {transaction}")
        report["checks"][f"{identity}_ids_exist_in_{transaction}"] = True

    # Train/test transaction IDs must be disjoint.
    train_path = str((ROOT / "train_transaction.csv").resolve()).replace("'", "''")
    test_path = str((ROOT / "test_transaction.csv").resolve()).replace("'", "''")
    overlap = con.execute(
        f"SELECT COUNT(*) FROM read_csv_auto('{train_path}', header=true, sample_size=200000) a "
        f"INNER JOIN read_csv_auto('{test_path}', header=true, sample_size=200000) b "
        "USING (TransactionID)"
    ).fetchone()[0]
    if overlap:
        raise ValueError(f"Train/test TransactionID overlap detected: {overlap}")
    report["checks"]["train_test_transaction_ids_disjoint"] = True
    report["checks"]["all_four_files_fully_scanned"] = True

    # Only after all source validation passes, convert each CSV to Parquet.
    parquet_dir = OUT / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    for filename in EXPECTED:
        source = str((ROOT / filename).resolve()).replace("'", "''")
        parquet_path = parquet_dir / filename.replace(".csv", ".parquet")
        destination = str(parquet_path.resolve()).replace("'", "''")
        con.execute(
            f"COPY (SELECT * FROM read_csv_auto('{source}', header=true, "
            f"sample_size=200000, ignore_errors=false)) TO '{destination}' "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        parquet_relation = f"read_parquet('{destination}')"
        parquet_rows = con.execute(f"SELECT COUNT(*) FROM {parquet_relation}").fetchone()[0]
        parquet_columns = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {parquet_relation}").fetchall()]
        source_info = report["files"][filename]
        if int(parquet_rows) != source_info["row_count"] or parquet_columns != [
            col["name"] for col in source_info["columns"]
        ]:
            raise ValueError(f"Parquet parity check failed for {filename}")
        source_info["parquet"] = {
            "file": parquet_path.name,
            "bytes": parquet_path.stat().st_size,
            "sha256": sha256(parquet_path),
            "row_count": int(parquet_rows),
            "column_count": len(parquet_columns),
            "compression": "ZSTD",
        }
        print(f"Parquet verified {parquet_path.name}: {parquet_rows:,} rows")

    report["validation_status"] = "passed"
    report["checks"]["parquet_row_and_column_parity"] = True
    report_path = OUT / "validation_report.json"
    manifest_path = OUT / "manifest.json"
    manifest = {
        "dataset": report["dataset"],
        "run_id": RUN_ID,
        "created_at_utc": report["created_at_utc"],
        "source": "Kaggle IEEE-CIS Fraud Detection competition",
        "license_note": "Access and use subject to Kaggle competition rules; private storage only.",
        "bucket": BUCKET,
        "prefix": PREFIX,
        "files": report["files"],
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["R2_ENDPOINT"],
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name=os.environ.get("R2_REGION", "auto"),
    )

    # Publish source CSVs, derived Parquet, then evidence files.
    for filename in EXPECTED:
        local = ROOT / filename
        key = f"raw/{PREFIX}/{filename}"
        s3.upload_file(str(local), BUCKET, key)
        s3.head_object(Bucket=BUCKET, Key=key)
        print(f"Uploaded and verified s3://{BUCKET}/{key}")

    for filename in EXPECTED:
        local = parquet_dir / filename.replace(".csv", ".parquet")
        key = f"processed/{PREFIX}/{local.name}"
        s3.upload_file(str(local), BUCKET, key)
        s3.head_object(Bucket=BUCKET, Key=key)
        print(f"Uploaded and verified s3://{BUCKET}/{key}")

    for local, key in [
        (manifest_path, f"manifests/{PREFIX}/{RUN_ID}/manifest.json"),
        (report_path, f"reports/{PREFIX}/{RUN_ID}/validation_report.json"),
    ]:
        s3.upload_file(str(local), BUCKET, key, ExtraArgs={"ContentType": "application/json"})
        s3.head_object(Bucket=BUCKET, Key=key)
        print(f"Uploaded and verified s3://{BUCKET}/{key}")

    print(json.dumps({
        "status": "success",
        "bucket": BUCKET,
        "source_files": len(EXPECTED),
        "parquet_files": len(EXPECTED),
        "manifest_key": f"manifests/{PREFIX}/{RUN_ID}/manifest.json",
        "report_key": f"reports/{PREFIX}/{RUN_ID}/validation_report.json",
    }, indent=2))
    con.close()


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        # Do not print environment variables or credential-bearing request details.
        print(f"PIPELINE_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
