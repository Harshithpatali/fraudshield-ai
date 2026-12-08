"""Validate the expected IEEE-CIS source CSV files without exposing their contents."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

EXPECTED = {
    "train_transaction.csv": {"TransactionID", "isFraud", "TransactionDT"},
    "train_identity.csv": {"TransactionID"},
    "test_transaction.csv": {"TransactionID", "TransactionDT"},
    "test_identity.csv": {"TransactionID"},
}


def inspect_csv(path: Path, required: set[str]) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset file is missing: {path.name}")
    header = pd.read_csv(path, nrows=0).columns.tolist()
    missing = sorted(required.difference(header))
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")
    # Read only the identifier and target columns needed for basic integrity checks.
    usecols = [c for c in ("TransactionID", "isFraud") if c in header]
    sample = pd.read_csv(path, usecols=usecols, nrows=100_000)
    result: dict[str, object] = {
        "file": path.name,
        "bytes": path.stat().st_size,
        "columns": len(header),
        "sample_rows_checked": len(sample),
        "required_columns_present": True,
    }
    if "TransactionID" in sample:
        result["sample_transaction_id_nulls"] = int(sample["TransactionID"].isna().sum())
    if "isFraud" in sample:
        result["sample_target_values"] = sorted(
            int(v) for v in sample["isFraud"].dropna().unique()
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/manifests/source_validation.json"))
    args = parser.parse_args()

    reports = [
        inspect_csv(args.data_dir / filename, required)
        for filename, required in EXPECTED.items()
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
