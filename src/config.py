"""Central configuration: every path is relative to the repository root, so the
project runs from any clone location without editing hardcoded paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
OUTPUTS = ROOT / "outputs"
FEATURES = OUTPUTS / "features.parquet"
PREP_REPORT = OUTPUTS / "prep_report.json"
SPLITS = OUTPUTS / "splits.json"
MODEL_BUNDLE = OUTPUTS / "model_bundle.joblib"
EXPERIMENT_LOG = OUTPUTS / "experiment_log.json"

SEED = 42

# Grain: one row = one employee. Primary key:
PRIMARY_KEY = "EmployeeNumber"
TARGET = "Attrition"            # raw label, "Yes" / "No"
TARGET_FLAG = "AttritionFlag"   # 1 = left the company

# Columns that hold one value for every row; dropped in preparation.
CONSTANT_COLUMNS = ["EmployeeCount", "Over18", "StandardHours"]

# Expected raw schema: column -> (kind, min, max) for numbers, or (kind, allowed set) for text.
RAW_SCHEMA = {
    "Age": ("int", 18, 65),
    "Attrition": ("cat", {"Yes", "No"}),
    "BusinessTravel": ("cat", {"Non-Travel", "Travel_Rarely", "Travel_Frequently"}),
    "DailyRate": ("int", 1, 2000),
    "Department": ("cat", {"Sales", "Research & Development", "Human Resources"}),
    "DistanceFromHome": ("int", 1, 50),
    "Education": ("int", 1, 5),
    "EducationField": ("cat", {"Life Sciences", "Medical", "Marketing", "Technical Degree",
                               "Human Resources", "Other"}),
    "EmployeeCount": ("int", 1, 1),
    "EmployeeNumber": ("int", 1, 100000),
    "EnvironmentSatisfaction": ("int", 1, 4),
    "Gender": ("cat", {"Female", "Male"}),
    "HourlyRate": ("int", 1, 200),
    "JobInvolvement": ("int", 1, 4),
    "JobLevel": ("int", 1, 5),
    "JobRole": ("cat", {"Sales Executive", "Research Scientist", "Laboratory Technician",
                        "Manufacturing Director", "Healthcare Representative", "Manager",
                        "Sales Representative", "Research Director", "Human Resources"}),
    "JobSatisfaction": ("int", 1, 4),
    "MaritalStatus": ("cat", {"Single", "Married", "Divorced"}),
    "MonthlyIncome": ("int", 1, 100000),
    "MonthlyRate": ("int", 1, 100000),
    "NumCompaniesWorked": ("int", 0, 20),
    "Over18": ("cat", {"Y"}),
    "OverTime": ("cat", {"Yes", "No"}),
    "PercentSalaryHike": ("int", 0, 100),
    "PerformanceRating": ("int", 1, 4),
    "RelationshipSatisfaction": ("int", 1, 4),
    "StandardHours": ("int", 80, 80),
    "StockOptionLevel": ("int", 0, 3),
    "TotalWorkingYears": ("int", 0, 60),
    "TrainingTimesLastYear": ("int", 0, 20),
    "WorkLifeBalance": ("int", 1, 4),
    "YearsAtCompany": ("int", 0, 60),
    "YearsInCurrentRole": ("int", 0, 60),
    "YearsSinceLastPromotion": ("int", 0, 60),
    "YearsWithCurrManager": ("int", 0, 60),
}

# Model inputs. Rates such as DailyRate/HourlyRate/MonthlyRate are excluded: they are
# undocumented, uncorrelated with MonthlyIncome, and add noise.
NUMERIC_FEATURES = [
    "Age", "DistanceFromHome", "Education", "EnvironmentSatisfaction", "JobInvolvement",
    "JobLevel", "JobSatisfaction", "MonthlyIncome", "NumCompaniesWorked", "PercentSalaryHike",
    "PerformanceRating", "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
    "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany", "YearsInCurrentRole",
    "YearsSinceLastPromotion", "YearsWithCurrManager",
    # engineered
    "TenureShareOfCareer", "YearsPerCompany", "IncomePerJobLevel", "PromotionGapShare",
]
CATEGORICAL_FEATURES = [
    "BusinessTravel", "Department", "EducationField", "Gender", "JobRole", "MaritalStatus",
    "OverTime",
]

# Split fractions (stratified on the target; disjoint by EmployeeNumber).
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.6, 0.2, 0.2

# Decision costs used for threshold tuning: missing a leaver (FN) is assumed to cost
# 5x an unnecessary retention conversation (FP). Documented in SYSTEM_CARD.md.
COST_FN = 5.0
COST_FP = 1.0
