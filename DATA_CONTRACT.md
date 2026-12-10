# Data Contract: IBM HR Analytics Employee Attrition

Every rule below is checked in code by `contract_checks()` in `src/prepare.py`. If any
check fails, preparation stops and no feature table is written. The checks are tested in
`tests/test_pipeline.py` (`test_raw_data_meets_contract`, `test_contract_catches_violations`).

## Provenance and licence
| Item | Value |
|---|---|
| File | `data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv` (227 KB, kept in the repo, so the project runs offline) |
| Origin | IBM Watson Analytics sample data "HR Employee Attrition & Performance", as redistributed on Kaggle (pavansubhasht/ibm-hr-analytics-attrition-dataset) |
| Nature | **Fictional** data created by IBM data scientists. No real employees are described. |
| Licence | IBM sample data, published for demonstration and teaching. Confirm the exact licence on the Kaggle dataset page before any non-educational reuse. |
| Integrity | SHA-256 of the raw file is recorded in `outputs/prep_report.json`, the model bundle and every experiment-log entry |

## Grain and keys
- **Grain:** one row = one employee, as a single snapshot. There is no date or time column.
- **Primary key:** `EmployeeNumber`, which must be unique and non-null.
- **Foreign keys:** none. The dataset is a single table.
- **Target:** `Attrition` (`Yes` = the employee left). Encoded as `AttritionFlag` (1/0).

## Columns, types and valid ranges
| Column | Type | Valid values / range | Meaning |
|---|---|---|---|
| Age | int | 18–65 | Years |
| Attrition | text | Yes, No | Target |
| BusinessTravel | text | Non-Travel, Travel_Rarely, Travel_Frequently | |
| DailyRate, HourlyRate, MonthlyRate | int | 1–2000 / 1–200 / 1–100000 | Undocumented pay rates; not used by the model |
| Department | text | Sales, Research & Development, Human Resources | |
| DistanceFromHome | int | 1–50 | Distance units are undocumented |
| Education | int | 1–5 | 1 Below College … 5 Doctor |
| EducationField | text | Life Sciences, Medical, Marketing, Technical Degree, Human Resources, Other | |
| EmployeeCount | int | 1 only | Constant; dropped |
| EmployeeNumber | int | 1–100000, unique | Primary key |
| EnvironmentSatisfaction, JobSatisfaction, RelationshipSatisfaction, JobInvolvement | int | 1–4 | 1 Low … 4 Very High |
| Gender | text | Female, Male | |
| JobLevel | int | 1–5 | |
| JobRole | text | 9 roles (see `src/config.py`) | |
| MaritalStatus | text | Single, Married, Divorced | |
| MonthlyIncome | int | 1–100000, never 0 | Currency undocumented |
| NumCompaniesWorked | int | 0–20 | 0 is a legitimate value, not a missing-value code (see below) |
| Over18 | text | Y only | Constant; dropped |
| OverTime | text | Yes, No | |
| PercentSalaryHike | int | 0–100 | |
| PerformanceRating | int | 1–4 | Only 3 and 4 occur |
| StandardHours | int | 80 only | Constant; dropped |
| StockOptionLevel | int | 0–3 | |
| TotalWorkingYears, YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, YearsWithCurrManager | int | 0–60 | |
| TrainingTimesLastYear | int | 0–20 | |
| WorkLifeBalance | int | 1–4 | 1 Bad … 4 Best |

## Cross-field rules
- `YearsAtCompany <= TotalWorkingYears`
- `YearsInCurrentRole`, `YearsWithCurrManager` and `YearsSinceLastPromotion` are each `<= YearsAtCompany`

## Missing values
- **Raw file:** no missing cells and no missing-value codes. Every column is checked for nulls.
- **Sentinel zeros:** a 0 in `MonthlyIncome`, `Age`, `JobLevel` or `DistanceFromHome` is
  impossible. It would be a disguised missing value, so it fails the contract.
- **Legitimate zeros:** `NumCompaniesWorked`, `TotalWorkingYears`, `YearsAtCompany`,
  `StockOptionLevel` and similar columns can truly be 0. They are kept as 0.
- **Engineered ratios:** when the denominator is 0, the ratio is undefined. It is stored as
  NULL/NaN (SQL `NULLIF`), **never zero-filled**:

  | Feature | Formula | Rows left missing |
  |---|---|---|
  | TenureShareOfCareer | YearsAtCompany ÷ TotalWorkingYears | 11 |
  | YearsPerCompany | TotalWorkingYears ÷ NumCompaniesWorked | 197 |
  | PromotionGapShare | YearsSinceLastPromotion ÷ YearsAtCompany | 44 |
  | IncomePerJobLevel | MonthlyIncome ÷ JobLevel | 0 |

  These NaNs are filled with the **training-set** median inside the model pipeline only.
- **At scoring time:** missing inputs are allowed, but the dashboard warns about each one.
  Numbers are filled with the training median and categories with the training mode.
  Unseen categories are ignored by the one-hot encoder, also with a warning.

## Row reconciliation (current data)
`raw_rows = 1,470 → validated_rows = 1,470 → feature_rows = 1,470 (0 dropped)`, logged by
`src/prepare.py` and shown in dashboard tab 1.
