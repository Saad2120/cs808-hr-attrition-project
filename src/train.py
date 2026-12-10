"""Leakage-safe model training.

Run from the repository root (after prepare.py):  python src/train.py

Protocol
- Split 60/20/20 into train / validation / test, stratified on the label. The data has one
  row per employee and no time column, so a split by EmployeeNumber is the correct
  "grouped" split: no employee can appear in two splits (tested).
- All preprocessing (median/mode imputation, scaling, one-hot encoding) lives inside a
  scikit-learn Pipeline and is fitted on the training rows only.
- Candidates share identical preprocessing and splits: a majority-class baseline, logistic
  regression and histogram gradient boosting, each with a small hyperparameter grid.
- The best model and the decision threshold are chosen on validation only (PR-AUC, then
  lowest expected cost). The frozen model is scored on the test set exactly once.
- Saves outputs/model_bundle.joblib, outputs/predictions.parquet and appends a run to
  outputs/experiment_log.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

FEATURES = config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES


def make_splits(df: pd.DataFrame) -> dict[str, list[int]]:
    """Stratified, employee-disjoint split. Returns EmployeeNumbers per split."""
    ids, y = df[config.PRIMARY_KEY], df[config.TARGET_FLAG]
    train_ids, rest_ids, _, y_rest = train_test_split(
        ids, y, test_size=config.VAL_FRAC + config.TEST_FRAC, stratify=y,
        random_state=config.SEED)
    val_share = config.VAL_FRAC / (config.VAL_FRAC + config.TEST_FRAC)
    val_ids, test_ids = train_test_split(
        rest_ids, test_size=1 - val_share, stratify=y_rest, random_state=config.SEED)
    return {k: sorted(int(i) for i in v)
            for k, v in {"train": train_ids, "val": val_ids, "test": test_ids}.items()}


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore",
                                                     sparse_output=False))])
    return ColumnTransformer([("num", numeric, config.NUMERIC_FEATURES),
                              ("cat", categorical, config.CATEGORICAL_FEATURES)])


def candidates() -> list[tuple[str, dict, object]]:
    grid: list[tuple[str, dict, object]] = [
        ("Majority baseline", {}, DummyClassifier(strategy="most_frequent")),
    ]
    for c in [0.01, 0.1, 1.0, 10.0]:
        grid.append(("Logistic regression", {"C": c},
                     LogisticRegression(C=c, class_weight="balanced", max_iter=5000,
                                        random_state=config.SEED)))
    for lr in [0.03, 0.1]:
        for depth in [2, 3]:
            grid.append(("Gradient boosting", {"learning_rate": lr, "max_depth": depth},
                         HistGradientBoostingClassifier(
                             learning_rate=lr, max_depth=depth, max_iter=300,
                             class_weight="balanced", l2_regularization=1.0,
                             random_state=config.SEED)))
    return grid


def expected_cost(y: np.ndarray, pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return float(config.COST_FN * fn + config.COST_FP * fp)


def best_threshold(y: np.ndarray, proba: np.ndarray) -> float:
    """Threshold with the lowest expected cost on the given (validation) labels."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    costs = [expected_cost(y, (proba >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmin(costs))])


def metrics_at(y: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    single_class = len(np.unique(proba)) == 1
    return {
        "roc_auc": 0.5 if single_class else round(float(roc_auc_score(y, proba)), 4),
        "pr_auc": round(float(average_precision_score(y, proba)), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "expected_cost": expected_cost(y, pred),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "threshold": threshold,
        "n": int(len(y)),
        "positives": int(y.sum()),
    }


def data_hash(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()


def main() -> dict:
    df = pd.read_parquet(config.FEATURES)
    splits = make_splits(df)
    config.SPLITS.write_text(json.dumps(splits))
    part = {k: df[df[config.PRIMARY_KEY].isin(v)].reset_index(drop=True) for k, v in splits.items()}
    X = {k: v[FEATURES] for k, v in part.items()}
    y = {k: v[config.TARGET_FLAG].to_numpy() for k, v in part.items()}
    print("Split sizes:", {k: len(v) for k, v in y.items()},
          "leavers:", {k: int(v.sum()) for k, v in y.items()})

    # 1. Fit every candidate on train, score on validation only.
    results = []
    for name, params, est in candidates():
        pipe = Pipeline([("prep", make_preprocessor()), ("model", est)])
        pipe.fit(X["train"], y["train"])
        proba_val = pipe.predict_proba(X["val"])[:, 1]
        thr = 0.5 if name == "Majority baseline" else best_threshold(y["val"], proba_val)
        val = metrics_at(y["val"], proba_val, thr)
        results.append({"model": name, "params": params, "pipe": pipe, "val": val})
        print(f"  {name:20s} {json.dumps(params):40s} val PR-AUC={val['pr_auc']:.3f} "
              f"ROC-AUC={val['roc_auc']:.3f} thr={thr:.2f} cost={val['expected_cost']:.0f}")

    # 2. Best configuration per model family (by validation PR-AUC), then overall winner.
    best_per_family = {}
    for r in results:
        cur = best_per_family.get(r["model"])
        if cur is None or r["val"]["pr_auc"] > cur["val"]["pr_auc"]:
            best_per_family[r["model"]] = r
    winner = max((r for r in best_per_family.values() if r["model"] != "Majority baseline"),
                 key=lambda r: r["val"]["pr_auc"])

    # 3. Score each family's frozen best on test, once.
    summary = {}
    pred_frames = []
    for fam, r in best_per_family.items():
        thr = r["val"]["threshold"]
        proba = {k: r["pipe"].predict_proba(X[k])[:, 1] for k in ("val", "test")}
        r["test"] = metrics_at(y["test"], proba["test"], thr)
        summary[fam] = {"params": r["params"], "val": r["val"], "test": r["test"]}
        for k in ("val", "test"):
            pred_frames.append(pd.DataFrame({
                config.PRIMARY_KEY: part[k][config.PRIMARY_KEY], "split": k, "model": fam,
                "y_true": y[k], "proba": proba[k]}))
    print(f"Selected: {winner['model']} {winner['params']} "
          f"(threshold {winner['val']['threshold']:.2f}) -> test PR-AUC "
          f"{winner['test']['pr_auc']:.3f}, ROC-AUC {winner['test']['roc_auc']:.3f}, "
          f"recall {winner['test']['recall']:.2f}, precision {winner['test']['precision']:.2f}")
    pd.concat(pred_frames).to_parquet(config.OUTPUTS / "predictions.parquet", index=False)

    # 4. Save the frozen artifact with what the dashboard needs to validate inputs.
    train_df = part["train"]
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    hashes = {"features_sha256": data_hash(df),
              "raw_sha256": json.loads(config.PREP_REPORT.read_text())["raw_sha256"]}
    bundle = {
        "pipeline": winner["pipe"],
        "model_name": winner["model"],
        "params": winner["params"],
        "threshold": winner["val"]["threshold"],
        "numeric_features": config.NUMERIC_FEATURES,
        "categorical_features": config.CATEGORICAL_FEATURES,
        "numeric_ranges": {c: [float(train_df[c].min()), float(train_df[c].max())]
                           for c in config.NUMERIC_FEATURES},
        "categories": {c: sorted(train_df[c].dropna().unique().tolist())
                       for c in config.CATEGORICAL_FEATURES},
        "metrics": summary,
        "cost_fn": config.COST_FN, "cost_fp": config.COST_FP,
        "trained_at": now, "sklearn_version": sklearn.__version__, **hashes,
    }
    joblib.dump(bundle, config.MODEL_BUNDLE)

    # 5. Append to the structured experiment log (one entry per candidate per run).
    log = json.loads(config.EXPERIMENT_LOG.read_text()) if config.EXPERIMENT_LOG.exists() else []
    run_id = now
    for r in results:
        log.append({
            "run_id": run_id, "timestamp": now, "model": r["model"], "params": r["params"],
            "split": {"method": "stratified, employee-disjoint", "seed": config.SEED,
                      "sizes": {k: len(v) for k, v in splits.items()}},
            "val_metrics": r["val"],
            "test_metrics": summary[r["model"]]["test"]
            if summary[r["model"]]["params"] == r["params"] else None,
            "selected": r is winner, **hashes,
        })
    config.EXPERIMENT_LOG.write_text(json.dumps(log, indent=2))
    print(f"Wrote {config.MODEL_BUNDLE.relative_to(config.ROOT)} and appended "
          f"{len(results)} entries to {config.EXPERIMENT_LOG.relative_to(config.ROOT)}")
    return bundle


if __name__ == "__main__":
    main()
