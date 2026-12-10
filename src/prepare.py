"""Deterministic data preparation.

Run from the repository root:  python src/prepare.py

1. Loads the raw IBM HR CSV with DuckDB (explicit dtypes, nothing inferred silently).
2. Checks it against the Data Contract (DATA_CONTRACT.md); stops on any violation.
3. Cleans and engineers features in one DuckDB SQL query built from CTEs.
   Undefined ratios (division by zero) become NULL/NaN on purpose; they are never
   filled with 0. Imputation happens later, inside the train-only model pipeline.
4. Writes outputs/features.parquet and outputs/prep_report.json, which holds the row
   reconciliation counts, missingness per column and the result of every contract check.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

DUCK_TYPES = {"int": "BIGINT", "cat": "VARCHAR"}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_raw(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Read the CSV with the dtypes the contract declares (a bad value raises an error)."""
    types = {c: DUCK_TYPES[spec[0]] for c, spec in config.RAW_SCHEMA.items()}
    con.execute(
        "CREATE OR REPLACE TABLE raw AS SELECT * FROM read_csv(?, header=true, columns=?)",
        [str(config.RAW_CSV), types],
    )
    return con.execute("SELECT * FROM raw").df()


def contract_checks(raw: pd.DataFrame) -> list[dict]:
    """Return one record per check: {check, passed, detail}."""
    checks: list[dict] = []

    def add(name: str, passed: bool, detail: str = "") -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    expected = set(config.RAW_SCHEMA)
    missing_cols = sorted(expected - set(raw.columns))
    extra_cols = sorted(set(raw.columns) - expected)
    add("All contract columns present", not missing_cols, f"missing={missing_cols}")
    add("No unexpected columns", not extra_cols, f"extra={extra_cols}")

    pk = raw[config.PRIMARY_KEY]
    add("Primary key EmployeeNumber is unique", pk.is_unique,
        f"duplicates={int(pk.duplicated().sum())}")
    add("Primary key has no nulls", pk.notna().all(), f"nulls={int(pk.isna().sum())}")

    for col, spec in config.RAW_SCHEMA.items():
        if col not in raw:
            continue
        s = raw[col]
        nulls = int(s.isna().sum())
        if spec[0] == "int":
            lo, hi = spec[1], spec[2]
            bad = int(((s < lo) | (s > hi)).sum())
            add(f"{col} within [{lo}, {hi}]", bad == 0,
                f"out_of_range={bad}, nulls={nulls}, observed=[{s.min()}, {s.max()}]")
        else:
            allowed = spec[1]
            bad_vals = sorted(set(s.dropna().unique()) - allowed)
            add(f"{col} in allowed categories", not bad_vals, f"unexpected={bad_vals}, nulls={nulls}")

    # Sentinel-zero checks: zero is impossible for these, so a 0 would be a disguised missing value.
    for col in ["MonthlyIncome", "Age", "JobLevel", "DistanceFromHome"]:
        zeros = int((raw[col] == 0).sum())
        add(f"No sentinel zeros in {col}", zeros == 0, f"zeros={zeros}")

    # Cross-field logic: tenure cannot exceed career length, role/manager tenure cannot exceed tenure.
    add("YearsAtCompany <= TotalWorkingYears",
        (raw["YearsAtCompany"] <= raw["TotalWorkingYears"]).all(),
        f"violations={int((raw['YearsAtCompany'] > raw['TotalWorkingYears']).sum())}")
    for col in ["YearsInCurrentRole", "YearsWithCurrManager", "YearsSinceLastPromotion"]:
        v = int((raw[col] > raw["YearsAtCompany"]).sum())
        add(f"{col} <= YearsAtCompany", v == 0, f"violations={v}")
    return checks


# Step 1: keep contract-valid rows only (guards against future bad extracts)
VALIDATED_SQL = """
CREATE OR REPLACE VIEW validated AS
SELECT *
FROM raw
WHERE EmployeeNumber IS NOT NULL
  AND Attrition IN ('Yes', 'No')
  AND MonthlyIncome > 0
  AND YearsAtCompany <= TotalWorkingYears
"""

FEATURE_SQL = """
WITH
-- Step 2: drop constant columns, encode the label
cleaned AS (
    SELECT * EXCLUDE (EmployeeCount, Over18, StandardHours),
           CASE WHEN Attrition = 'Yes' THEN 1 ELSE 0 END AS AttritionFlag
    FROM validated
),
-- Step 3: engineered ratios; NULLIF keeps undefined ratios as NULL, never 0
engineered AS (
    SELECT *,
           YearsAtCompany / NULLIF(TotalWorkingYears, 0)          AS TenureShareOfCareer,
           TotalWorkingYears / NULLIF(NumCompaniesWorked, 0)      AS YearsPerCompany,
           MonthlyIncome / NULLIF(JobLevel, 0)                    AS IncomePerJobLevel,
           YearsSinceLastPromotion / NULLIF(YearsAtCompany, 0)    AS PromotionGapShare
    FROM cleaned
),
-- Step 4: readable bands for the dashboard (not used as model inputs)
banded AS (
    SELECT *,
           CASE WHEN Age < 25 THEN '18-24' WHEN Age < 35 THEN '25-34'
                WHEN Age < 45 THEN '35-44' WHEN Age < 55 THEN '45-54' ELSE '55+' END AS AgeGroup,
           CASE WHEN MonthlyIncome < 3000 THEN '1 Low (<3K)'
                WHEN MonthlyIncome < 6000 THEN '2 Medium (3-6K)'
                WHEN MonthlyIncome < 10000 THEN '3 High (6-10K)'
                ELSE '4 Very High (10K+)' END AS IncomeBand,
           CASE WHEN YearsAtCompany <= 2 THEN '1 0-2 yrs' WHEN YearsAtCompany <= 5 THEN '2 3-5 yrs'
                WHEN YearsAtCompany <= 10 THEN '3 6-10 yrs' ELSE '4 10+ yrs' END AS TenureBand
    FROM engineered
)
SELECT * FROM banded ORDER BY EmployeeNumber
"""


def main() -> dict:
    config.OUTPUTS.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    raw = load_raw(con)
    checks = contract_checks(raw)
    failed = [c for c in checks if not c["passed"]]

    counts = {"raw_rows": int(con.execute("SELECT COUNT(*) FROM raw").fetchone()[0])}
    con.execute(VALIDATED_SQL)
    counts["validated_rows"] = int(con.execute("SELECT COUNT(*) FROM validated").fetchone()[0])
    features = con.execute(FEATURE_SQL).df()
    counts["feature_rows"] = len(features)
    counts["rows_dropped"] = counts["raw_rows"] - counts["feature_rows"]
    con.close()

    missing = {c: int(n) for c, n in features.isna().sum().items() if n > 0}
    report = {
        "source_file": config.RAW_CSV.name,
        "raw_sha256": file_sha256(config.RAW_CSV),
        "grain": "one row = one employee (EmployeeNumber)",
        "row_counts": counts,
        "attrition_rate": round(float(features[config.TARGET_FLAG].mean()), 4),
        "missing_after_prep": missing,
        "contract_checks": checks,
        "contract_passed": not failed,
    }
    config.PREP_REPORT.write_text(json.dumps(report, indent=2))

    print("Row reconciliation:", " -> ".join(f"{k}={v}" for k, v in counts.items()))
    print(f"Contract checks: {len(checks) - len(failed)}/{len(checks)} passed")
    print("Missing values kept as NaN (imputed later, train-only):", missing or "none")
    if failed:
        for c in failed:
            print("  FAILED:", c["check"], c["detail"])
        raise SystemExit("Data Contract violated; features not written.")

    features.to_parquet(config.FEATURES, index=False)
    print(f"Wrote {config.FEATURES.relative_to(config.ROOT)} ({len(features)} rows, "
          f"{features.shape[1]} columns)")
    return report


if __name__ == "__main__":
    main()
