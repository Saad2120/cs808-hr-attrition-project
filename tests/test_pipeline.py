"""Automated tests: data contract, leakage defences and an end-to-end smoke test.

Run from the repository root:  python -m pytest
If the pipeline outputs do not exist yet, the session fixture builds them first.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, prepare, train  # noqa: E402
from src.features import add_engineered_features  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def built_outputs():
    if not config.FEATURES.exists() or not config.PREP_REPORT.exists():
        prepare.main()
    if not config.MODEL_BUNDLE.exists() or not config.SPLITS.exists():
        train.main()


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    con = duckdb.connect()
    df = prepare.load_raw(con)
    con.close()
    return df


@pytest.fixture(scope="session")
def features() -> pd.DataFrame:
    return pd.read_parquet(config.FEATURES)


@pytest.fixture(scope="session")
def bundle() -> dict:
    return joblib.load(config.MODEL_BUNDLE)


@pytest.fixture(scope="session")
def splits() -> dict:
    return json.loads(config.SPLITS.read_text())


# ---------------------------------------------------------------- 1. Schema & contract
def test_raw_data_meets_contract(raw):
    failed = [c for c in prepare.contract_checks(raw) if not c["passed"]]
    assert failed == [], failed


def test_contract_catches_violations(raw):
    """The checks must actually fail on bad data, not pass everything."""
    bad = raw.copy()
    bad.loc[1, config.PRIMARY_KEY] = bad.loc[0, config.PRIMARY_KEY]   # duplicate key
    bad.loc[2, "MonthlyIncome"] = 0                                      # sentinel zero
    bad.loc[3, "Age"] = 130                                              # out of range
    bad["Department"] = bad["Department"].astype(object)
    bad.loc[4, "Department"] = "Finance"                                 # unknown category
    failed = {c["check"] for c in prepare.contract_checks(bad) if not c["passed"]}
    assert "Primary key EmployeeNumber is unique" in failed
    assert "No sentinel zeros in MonthlyIncome" in failed
    assert "Age within [18, 65]" in failed
    assert "Department in allowed categories" in failed


def test_feature_table_schema_and_reconciliation(raw, features):
    required = set(config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES
                   + [config.PRIMARY_KEY, config.TARGET_FLAG])
    assert required <= set(features.columns)
    assert not set(config.CONSTANT_COLUMNS) & set(features.columns)
    assert features[config.PRIMARY_KEY].is_unique
    assert len(features) == len(raw), "rows vanished during preparation"
    report = json.loads(config.PREP_REPORT.read_text())
    counts = report["row_counts"]
    assert counts["raw_rows"] >= counts["validated_rows"] >= counts["feature_rows"]
    assert counts["feature_rows"] == len(features)
    assert counts["raw_rows"] - counts["feature_rows"] == counts["rows_dropped"]
    assert set(features[config.TARGET_FLAG].unique()) == {0, 1}
    assert (features[config.TARGET_FLAG] == (features[config.TARGET] == "Yes")).all()
    for col in config.NUMERIC_FEATURES:
        assert pd.api.types.is_numeric_dtype(features[col]), col
    assert features["MonthlyIncome"].min() > 0
    assert features["Age"].between(18, 65).all()


def test_undefined_ratios_stay_missing_not_zero(features):
    no_career = features["TotalWorkingYears"] == 0
    assert no_career.any()
    assert features.loc[no_career, "TenureShareOfCareer"].isna().all()
    assert features.loc[features["NumCompaniesWorked"] == 0, "YearsPerCompany"].isna().all()
    ratios = features[["TenureShareOfCareer", "YearsPerCompany", "PromotionGapShare"]]
    assert np.isfinite(ratios.to_numpy(dtype=float)[~ratios.isna().to_numpy()]).all()


def test_python_features_match_sql(features):
    cols = ["TenureShareOfCareer", "YearsPerCompany", "IncomePerJobLevel", "PromotionGapShare"]
    recomputed = add_engineered_features(features.drop(columns=cols))
    pd.testing.assert_frame_equal(recomputed[cols].astype(float), features[cols].astype(float),
                                  check_exact=False, rtol=1e-9)


def test_prepare_is_deterministic():
    def run() -> pd.DataFrame:
        con = duckdb.connect()
        prepare.load_raw(con)
        con.execute(prepare.VALIDATED_SQL)
        out = con.execute(prepare.FEATURE_SQL).df()
        con.close()
        return out
    pd.testing.assert_frame_equal(run(), run())


# ---------------------------------------------------------------- 2. Split & leakage
def test_splits_are_disjoint_and_complete(features, splits):
    tr, va, te = (set(splits[k]) for k in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert tr | va | te == set(features[config.PRIMARY_KEY])
    rates = {k: features[features[config.PRIMARY_KEY].isin(v)][config.TARGET_FLAG].mean()
             for k, v in splits.items()}
    assert max(rates.values()) - min(rates.values()) < 0.02, rates   # stratified


def test_preprocessing_fitted_on_train_only(features, splits, bundle):
    train_rows = features[features[config.PRIMARY_KEY].isin(splits["train"])]
    num = bundle["pipeline"].named_steps["prep"].named_transformers_["num"]
    np.testing.assert_allclose(num.named_steps["impute"].statistics_,
                               train_rows[config.NUMERIC_FEATURES].median().to_numpy())
    imputed_train = train_rows[config.NUMERIC_FEATURES].fillna(
        train_rows[config.NUMERIC_FEATURES].median())
    np.testing.assert_allclose(num.named_steps["scale"].mean_, imputed_train.mean().to_numpy())
    # Sanity: full-data statistics differ, so the test would catch a leak.
    imputed_all = features[config.NUMERIC_FEATURES].fillna(
        features[config.NUMERIC_FEATURES].median())
    assert not np.allclose(num.named_steps["scale"].mean_, imputed_all.mean().to_numpy())


def test_selected_model_beats_baseline_on_test(bundle):
    m = bundle["metrics"]
    assert bundle["model_name"] != "Majority baseline"
    assert m[bundle["model_name"]]["test"]["pr_auc"] > m["Majority baseline"]["test"]["pr_auc"] + 0.1
    assert m[bundle["model_name"]]["test"]["roc_auc"] > 0.65


def test_experiment_log_is_structured(bundle):
    log = json.loads(config.EXPERIMENT_LOG.read_text())
    last_run = [e for e in log if e["run_id"] == log[-1]["run_id"]]
    assert sum(e["selected"] for e in last_run) == 1
    for e in last_run:
        assert {"timestamp", "model", "params", "split", "val_metrics", "features_sha256",
                "raw_sha256"} <= set(e)
    assert last_run[0]["features_sha256"] == bundle["features_sha256"]


# ---------------------------------------------------------------- 3. End-to-end smoke test
def test_saved_model_scores_valid_missing_and_unseen_inputs(features, bundle):
    cols = bundle["numeric_features"] + bundle["categorical_features"]
    sample = features[cols].head(10).copy()
    sample.loc[sample.index[:3], ["MonthlyIncome", "Age", "YearsPerCompany"]] = np.nan
    sample["JobRole"] = sample["JobRole"].astype(object)
    sample["Department"] = sample["Department"].astype(object)
    sample.loc[sample.index[3], "JobRole"] = "Chief Vibes Officer"     # unseen category
    sample.loc[sample.index[4], "Department"] = None                    # missing category
    proba = bundle["pipeline"].predict_proba(sample)[:, 1]
    assert proba.shape == (10,)
    assert np.isfinite(proba).all() and ((proba >= 0) & (proba <= 1)).all()
    assert 0 < bundle["threshold"] < 1
