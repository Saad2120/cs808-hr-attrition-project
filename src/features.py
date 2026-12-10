"""Python mirror of the engineered features in prepare.py's SQL.

Used at scoring time (dashboard What-If tab, CSV uploads) so a new employee record gets
exactly the same derived columns the model was trained on. tests/test_pipeline.py checks
that this function reproduces the SQL output row for row.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    """num / den, with NaN (not 0, not inf) when den is 0 or missing."""
    num = pd.to_numeric(num, errors="coerce").astype("float64")
    den = pd.to_numeric(den, errors="coerce").astype("float64")
    return num / den.where(den != 0, np.nan)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["TenureShareOfCareer"] = _safe_ratio(out["YearsAtCompany"], out["TotalWorkingYears"])
    out["YearsPerCompany"] = _safe_ratio(out["TotalWorkingYears"], out["NumCompaniesWorked"])
    out["IncomePerJobLevel"] = _safe_ratio(out["MonthlyIncome"], out["JobLevel"])
    out["PromotionGapShare"] = _safe_ratio(out["YearsSinceLastPromotion"], out["YearsAtCompany"])
    return out
