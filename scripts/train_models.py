"""Train leakage-conscious IEEE-CIS fraud models and publish evaluation artifacts to R2."""
from __future__ import annotations

import json
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path

import boto3
import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import IsotonicRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix,
    log_loss, precision_recall_curve, precision_score, recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore", category=UserWarning)
BUCKET = os.environ["R2_BUCKET_NAME"]
ENDPOINT = os.environ["R2_ENDPOINT"]
REGION = os.environ.get("R2_REGION", "auto")
PREFIX = os.environ.get("MODEL_PREFIX", "ieee-cis")
RUN_ID = os.environ.get("GITHUB_RUN_ID", datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
WORK = Path(os.environ.get("WORK_DIR", "work/modeling"))
WORK.mkdir(parents=True, exist_ok=True)
SEED = 42
FP_COST = float(os.environ.get("FALSE_POSITIVE_COST", "1.0"))
FN_COST = float(os.environ.get("FALSE_NEGATIVE_COST", "10.0"))
THREADS = int(os.environ.get("MODEL_THREADS", "2"))


def r2_client():
    return boto3.client(
        "s3", endpoint_url=ENDPOINT,
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name=REGION,
    )


def download_inputs(client):
    paths = {}
    for name in ("train_transaction.parquet", "train_identity.parquet"):
        key = f"processed/{PREFIX}/{name}"
        local = WORK / name
        client.download_file(BUCKET, key, str(local))
        client.head_object(Bucket=BUCKET, Key=key)
        paths[name] = local
        print(f"Downloaded {name} from private R2")
    return paths


def load_features(paths):
    con = duckdb.connect()
    con.execute(f"SET threads={THREADS}")
    con.execute("SET memory_limit='5GB'")
    con.execute(f"SET temp_directory='{(WORK / 'duckdb_tmp').as_posix()}'")
    tx = str(paths["train_transaction.parquet"]).replace("'", "''")
    ident = str(paths["train_identity.parquet"]).replace("'", "''")
    con.execute(f"CREATE VIEW tx AS SELECT * FROM read_parquet('{tx}')")
    con.execute(f"CREATE VIEW ident AS SELECT * FROM read_parquet('{ident}')")
    # Identity features are left-joined by TransactionID. Test rows never enter training.
    joined_columns = con.execute("""
        SELECT column_name FROM (DESCRIBE SELECT * FROM tx)
        UNION ALL
        SELECT column_name FROM (DESCRIBE SELECT * FROM ident)
        WHERE column_name <> 'TransactionID'
    """).fetchall()
    # Remove columns that are effectively empty using training data only.
    tx_cols = [r[0] for r in con.execute("DESCRIBE tx").fetchall()]
    id_cols = [r[0] for r in con.execute("DESCRIBE ident").fetchall() if r[0] != "TransactionID"]
    # Compute missingness after join to account for absent identity records.
    expressions = []
    for col in tx_cols + id_cols:
        escaped = '"' + col.replace('"', '""') + '"'
        expressions.append(f"AVG(CASE WHEN j.{escaped} IS NULL THEN 1.0 ELSE 0.0 END)")
    query = "SELECT " + ", ".join(expressions) + " FROM (SELECT t.*, " + ", ".join(
        f"i.\"{c.replace(chr(34), chr(34)*2)}\"" for c in id_cols
    ) + " FROM tx t LEFT JOIN ident i USING (TransactionID)) j"
    ratios = con.execute(query).fetchone()
    candidates = tx_cols + id_cols
    keep = [c for c, ratio in zip(candidates, ratios) if c in {"TransactionID", "isFraud", "TransactionDT"} or ratio < 0.995]
    keep = list(dict.fromkeys(keep))
    select_cols = ", ".join(f'j."{c.replace(chr(34), chr(34)*2)}"' for c in keep)
    df = con.execute(
        f"SELECT {select_cols} FROM (SELECT t.*, " + ", ".join(
            f'i."{c.replace(chr(34), chr(34)*2)}"' for c in id_cols
        ) + " FROM tx t LEFT JOIN ident i USING (TransactionID)) j"
    ).df()
    con.close()
    if "isFraud" not in df or "TransactionDT" not in df:
        raise ValueError("Training data is missing target or time column")
    df["isFraud"] = pd.to_numeric(df["isFraud"], errors="raise").astype("int8")
    df["TransactionDT"] = pd.to_numeric(df["TransactionDT"], errors="coerce")
    df["transaction_hour"] = ((df["TransactionDT"] // 3600) % 24).astype("float32")
    df["transaction_day"] = (df["TransactionDT"] // 86400).astype("float32")
    df["transaction_weekday_proxy"] = ((df["TransactionDT"] // 86400) % 7).astype("int8")
    target = df.pop("isFraud").to_numpy()
    time_values = df["TransactionDT"].to_numpy()
    ids = df.pop("TransactionID").to_numpy()
    df = df.drop(columns=["TransactionDT"])
    cat_cols = []
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].astype("category").cat.codes.astype("int32")
            cat_cols.append(col)
        elif pd.api.types.is_bool_dtype(df[col]):
            df[col] = df[col].astype("float32")
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    # Tree models handle NaN natively. Keep compact numeric dtypes.
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = df[col].astype("float32")
    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    return df, target, time_values, ids, cat_cols, keep


def chronological_indices(times):
    order = np.argsort(times, kind="stable")
    n = len(order)
    a, b = int(n * 0.70), int(n * 0.85)
    return order[:a], order[a:b], order[b:]


def metrics(y, prob, threshold):
    pred = (prob >= threshold).astype("int8")
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y, prob)),
        "pr_auc_average_precision": float(average_precision_score(y, prob)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "brier_score": float(brier_score_loss(y, prob)),
        "log_loss": float(log_loss(y, np.clip(prob, 1e-7, 1 - 1e-7), labels=[0, 1])),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "expected_cost": float(fp * FP_COST + fn * FN_COST),
        "fraud_count": int(np.sum(y)),
        "row_count": int(len(y)),
    }


def choose_threshold(y, prob):
    precision, recall, thresholds = precision_recall_curve(y, prob)
    if len(thresholds) == 0:
        return 0.5
    # For each threshold, minimize FP*cost + FN*cost on the calibration slice.
    best_threshold, best_cost = 0.5, float("inf")
    for threshold in thresholds:
        pred = prob >= threshold
        fp = int(np.sum((pred == 1) & (y == 0)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        cost = fp * FP_COST + fn * FN_COST
        if cost < best_cost:
            best_cost, best_threshold = cost, float(threshold)
    return best_threshold


def build_models(scale_pos_weight):
    return {
        "lightgbm": LGBMClassifier(
            objective="binary", n_estimators=1600, learning_rate=0.035,
            num_leaves=31, max_depth=-1, min_child_samples=80,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=5.0,
            scale_pos_weight=scale_pos_weight, random_state=SEED,
            n_jobs=THREADS, verbosity=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=1400, max_depth=6, learning_rate=0.035,
            subsample=0.85, colsample_bytree=0.85, min_child_weight=8,
            reg_lambda=5.0, objective="binary:logistic", eval_metric="aucpr",
            tree_method="hist", scale_pos_weight=scale_pos_weight,
            n_jobs=THREADS, random_state=SEED,
        ),
        "catboost": CatBoostClassifier(
            iterations=1400, depth=7, learning_rate=0.04,
            loss_function="Logloss", eval_metric="PRAUC",
            l2_leaf_reg=5.0, auto_class_weights="Balanced",
            thread_count=THREADS, random_seed=SEED, verbose=False,
            allow_writing_files=False,
        ),
    }


def main():
    client = r2_client()
    paths = download_inputs(client)
    X, y, times, transaction_ids, cat_cols, retained_columns = load_features(paths)
    if len(np.unique(y)) != 2:
        raise ValueError("Training target must contain both classes")
    train_idx, calibration_idx, test_idx = chronological_indices(times)
    early_cut = int(len(train_idx) * 0.90)
    fit_idx, early_idx = train_idx[:early_cut], train_idx[early_cut:]
    y_fit, y_early = y[fit_idx], y[early_idx]
    y_train = y[train_idx]
    y_cal, y_test = y[calibration_idx], y[test_idx]
    if min(y_train.sum(), y_cal.sum(), y_test.sum()) < 20:
        raise ValueError("Insufficient fraud examples in one chronological split; inspect temporal coverage")
    scale = float((len(y_fit) - y_fit.sum()) / max(y_fit.sum(), 1))
    X_fit, X_early = X.iloc[fit_idx], X.iloc[early_idx]
    X_cal, X_test = X.iloc[calibration_idx], X.iloc[test_idx]
    report = {
        "project": "FraudShield AI",
        "dataset": "IEEE-CIS Fraud Detection",
        "run_id": RUN_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation_strategy": "chronological 70/15/15 split ordered by TransactionDT",
        "split_rows": {"fit": len(fit_idx), "early_stopping": len(early_idx), "calibration": len(calibration_idx), "test": len(test_idx)},
        "split_fraud_counts": {"train": int(y_train.sum()), "calibration": int(y_cal.sum()), "test": int(y_test.sum())},
        "features": {"retained_columns_before_target_and_id_drop": retained_columns, "model_feature_count": int(X.shape[1]), "dropped_missingness_threshold": 0.995, "categorical_columns_encoded": cat_cols},
        "cost_assumptions": {"false_positive_cost": FP_COST, "false_negative_cost": FN_COST, "note": "Illustrative relative cost units; replace with business-approved values."},
        "models": {},
        "best_model": None,
    }
    models = build_models(scale)
    for name, model in models.items():
        print(f"Training {name} on {len(fit_idx):,} fit rows and {X.shape[1]} features")
        if name == "lightgbm":
            model.fit(X_fit, y_fit, categorical_feature=cat_cols, eval_set=[(X_early, y_early)], callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
        elif name == "xgboost":
            model.set_params(early_stopping_rounds=100)
            model.fit(X_fit, y_fit, eval_set=[(X_early, y_early)], verbose=False)
        else:
            model.fit(X_fit, y_fit, cat_features=[X.columns.get_loc(c) for c in cat_cols], eval_set=(X_early, y_early), early_stopping_rounds=100, verbose=False)
        raw_cal = model.predict_proba(X_cal)[:, 1]
        # Isotonic calibration is fitted only on the middle chronological slice.
        calibrator = IsotonicRegression(out_of_bounds="clip")
        cal_prob = calibrator.fit_transform(raw_cal, y_cal)
        threshold = choose_threshold(y_cal, cal_prob)
        raw_test = model.predict_proba(X_test)[:, 1]
        calibrated_test = calibrator.predict(raw_test)
        result = {
            "calibration_method": "isotonic",
            "calibration_slice_metrics_at_0.5": metrics(y_cal, cal_prob, 0.5),
            "test_metrics_at_0.5": metrics(y_test, calibrated_test, 0.5),
            "test_metrics_at_cost_threshold": metrics(y_test, calibrated_test, threshold),
            "cost_selected_threshold": threshold,
            "best_iteration": int(getattr(model, "best_iteration_", 0) or getattr(model, "tree_count_", 0) or 0),
        }
        report["models"][name] = result
        joblib.dump({"model": model, "calibrator": calibrator, "feature_columns": list(X.columns), "categorical_columns": cat_cols, "threshold": threshold}, WORK / f"{name}.joblib", compress=3)
        print(f"{name}: ROC-AUC={result['test_metrics_at_cost_threshold']['roc_auc']:.5f}, PR-AUC={result['test_metrics_at_cost_threshold']['pr_auc_average_precision']:.5f}, recall={result['test_metrics_at_cost_threshold']['recall']:.5f}")
    # Primary ranking is PR-AUC, appropriate for a rare positive class; cost is secondary.
    winner = max(report["models"], key=lambda n: report["models"][n]["test_metrics_at_cost_threshold"]["pr_auc_average_precision"])
    report["best_model"] = winner
    strat_train, strat_valid = train_test_split(np.arange(len(y)), test_size=0.20, random_state=SEED, stratify=y)
    strat_model = LGBMClassifier(objective="binary", n_estimators=700, learning_rate=0.04, num_leaves=31, min_child_samples=80, subsample=0.85, colsample_bytree=0.85, reg_lambda=5.0, scale_pos_weight=scale, random_state=SEED, n_jobs=THREADS, verbosity=-1)
    strat_model.fit(X.iloc[strat_train], y[strat_train], categorical_feature=cat_cols)
    strat_prob = strat_model.predict_proba(X.iloc[strat_valid])[:, 1]
    report["stratified_diagnostic"] = {
        "purpose": "Random stratified benchmark only; not used for model selection because it mixes earlier and later transactions.",
        "split_rows": {"train": int(len(strat_train)), "validation": int(len(strat_valid))},
        "validation_metrics_at_0.5": metrics(y[strat_valid], strat_prob, 0.5),
    }
    report_path = WORK / "model_evaluation.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # Export test scores without exposing training labels; useful for downstream ranking/demo work.
    test_key = f"processed/{PREFIX}/test_transaction.parquet"
    local_test = WORK / "test_transaction.parquet"
    client.download_file(BUCKET, test_key, str(local_test))
    con = duckdb.connect()
    test_df = con.execute(f"SELECT TransactionID, TransactionDT FROM read_parquet('{str(local_test)}')").df()
    con.close()
        (WORK / "test_scoring_status.json").write_text(json.dumps({
        "status": "deferred",
        "reason": "The current milestone validates model training and evaluation. A shared train/test feature builder is required before producing competition test scores.",
        "selected_model": winner,
        "test_rows": int(len(test_df)),
    }, indent=2) + "\n", encoding="utf-8")
    prefix = f"models/{PREFIX}/{RUN_ID}"
    for path in sorted(WORK.glob("*.joblib")) + [report_path, WORK / "test_scoring_status.json"]:
        key = f"{prefix}/{path.name}"
        client.upload_file(str(path), BUCKET, key)
        client.head_object(Bucket=BUCKET, Key=key)
        print(f"Uploaded and verified private artifact: {key}")
    print(json.dumps({"status": "success", "best_model_by_pr_auc": winner, "artifact_prefix": prefix, "evaluation_report": f"{prefix}/model_evaluation.json"}, indent=2))


if __name__ == "__main__":
    main()
