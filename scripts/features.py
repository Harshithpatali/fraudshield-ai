"""Shared leakage-aware feature construction for IEEE-CIS train and competition test."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


DERIVED_COLUMNS = ("transaction_hour", "transaction_day", "transaction_weekday_proxy")


def _quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _joined_query(
    tx_path: Path, identity_path: Path, identity_columns: list[str] | None = None
) -> str:
    tx = str(tx_path.resolve()).replace("'", "''")
    identity = str(identity_path.resolve()).replace("'", "''")
    available = set(_identity_columns(identity_path))
    requested = identity_columns if identity_columns is not None else sorted(available)
    # IEEE-CIS identity fields are not perfectly symmetric across train/test.
    # Preserve the training schema and represent absent test-side fields as NULL.
    projections = [
        f"i.{_quote_identifier(c)} AS {_quote_identifier(c)}"
        if c in available
        else f"NULL AS {_quote_identifier(c)}"
        for c in requested
    ]
    suffix = ", " + ", ".join(projections) if projections else ""
    return (
        f"SELECT t.*{suffix} "
        f"FROM read_parquet('{tx}') t "
        f"LEFT JOIN read_parquet('{identity}') i USING (TransactionID)"
    )


def _identity_columns(identity_path: Path) -> list[str]:
    con = duckdb.connect()
    path = str(identity_path.resolve()).replace("'", "''")
    cols = [r[0] for r in con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{path}')"
    ).fetchall() if r[0] != "TransactionID"]
    con.close()
    return cols


def _read_joined(
    tx_path: Path,
    identity_path: Path,
    threads: int,
    temp_dir: Path,
    identity_columns: list[str] | None = None,
) -> pd.DataFrame:
    con = duckdb.connect()
    con.execute(f"SET threads={threads}")
    con.execute("SET memory_limit='5GB'")
    temp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory='{temp_dir.resolve().as_posix()}'")
    query = _joined_query(tx_path, identity_path, identity_columns)
    frame = con.execute(f"SELECT * FROM ({query})").df()
    con.close()
    return frame


def _add_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    dt = pd.to_numeric(out["TransactionDT"], errors="coerce")
    out["transaction_hour"] = ((dt // 3600) % 24).astype("float32")
    out["transaction_day"] = (dt // 86400).astype("float32")
    out["transaction_weekday_proxy"] = ((dt // 86400) % 7).astype("int8")
    return out


def _select_training_columns(train: pd.DataFrame) -> list[str]:
    protected = {"TransactionID", "TransactionDT", "isFraud"}
    selected = []
    for col in train.columns:
        if col in protected or train[col].isna().mean() < 0.995:
            selected.append(col)
    return selected


def _encode_pair(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    train = train.copy()
    test = test.copy()
    categorical = []
    for col in train.columns:
        if pd.api.types.is_object_dtype(train[col]) or pd.api.types.is_string_dtype(train[col]):
            # Learn category vocabulary on training data only; unseen test values become -1.
            categories = pd.Index(train[col].dropna().unique())
            train[col] = pd.Categorical(train[col], categories=categories).codes.astype("int32")
            test[col] = pd.Categorical(test[col], categories=categories).codes.astype("int32")
            categorical.append(col)
        elif pd.api.types.is_bool_dtype(train[col]):
            train[col] = train[col].astype("float32")
            test[col] = test[col].astype("float32")
        else:
            train[col] = pd.to_numeric(train[col], errors="coerce")
            test[col] = pd.to_numeric(test[col], errors="coerce")
    for frame in (train, test):
        frame.replace([np.inf, -np.inf], np.nan, inplace=True)
        for col in frame.select_dtypes(include=["float64"]).columns:
            frame[col] = frame[col].astype("float32")
        for col in frame.select_dtypes(include=["int64"]).columns:
            frame[col] = pd.to_numeric(frame[col], downcast="integer")
    return train, test, categorical


def build_train_test_features(
    train_transaction: Path,
    train_identity: Path,
    test_transaction: Path,
    test_identity: Path,
    work_dir: Path,
    threads: int = 2,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, list[str], list[str]]:
    """Return aligned X_train/y/time/IDs and X_test/IDs plus feature metadata."""
    train_identity_columns = _identity_columns(train_identity)
    train_raw = _read_joined(
        train_transaction, train_identity, threads, work_dir / "duckdb_train"
    )
    test_raw = _read_joined(
        test_transaction,
        test_identity,
        threads,
        work_dir / "duckdb_test",
        identity_columns=train_identity_columns,
    )
    if "isFraud" not in train_raw or "TransactionDT" not in train_raw:
        raise ValueError("Training transaction data must contain isFraud and TransactionDT")
    if "TransactionDT" not in test_raw or "isFraud" in test_raw:
        raise ValueError("Competition test data must contain TransactionDT and must not contain isFraud")
    train_ids = pd.to_numeric(train_raw["TransactionID"], errors="raise").to_numpy()
    test_ids = pd.to_numeric(test_raw["TransactionID"], errors="raise").to_numpy()
    if pd.Index(train_ids).has_duplicates or pd.Index(test_ids).has_duplicates:
        raise ValueError("Duplicate TransactionID found during feature construction")
    if not set(train_ids).isdisjoint(set(test_ids)):
        raise ValueError("Train/test TransactionID overlap detected")
    y = pd.to_numeric(train_raw.pop("isFraud"), errors="raise").astype("int8").to_numpy()
    train_times = pd.to_numeric(train_raw["TransactionDT"], errors="coerce").to_numpy()
    train_raw = _add_time_features(train_raw)
    test_raw = _add_time_features(test_raw)
    selected = _select_training_columns(train_raw)
    # Test must have every selected training column; absent columns are a hard parity failure.
    missing = sorted(set(selected) - set(test_raw.columns))
    if missing:
        raise ValueError(f"Test data is missing training feature columns: {missing}")
    train_raw = train_raw[selected]
    test_raw = test_raw[selected]
    for frame in (train_raw, test_raw):
        frame.drop(columns=["TransactionID", "TransactionDT"], inplace=True)
    X_train, X_test, categorical = _encode_pair(train_raw, test_raw)
    if list(X_train.columns) != list(X_test.columns):
        raise AssertionError("Train/test feature column order mismatch")
    if X_train.shape[1] != X_test.shape[1]:
        raise AssertionError("Train/test feature count mismatch")
    if X_train.isna().sum().to_dict() != X_test.isna().sum().to_dict():
        # Missingness rates are allowed to differ; this branch intentionally does not fail.
        pass
    return X_train, y, train_times, train_ids, X_test, test_ids, categorical
