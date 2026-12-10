# CS-808 Semester Project: HR Attrition Pipeline & Interactive Dashboard

An end-to-end, locally reproducible pipeline that predicts which employees are at risk of
leaving. It uses the IBM HR Analytics attrition dataset (1,470 employees, 16.1% attrition).

- **Prepare:** DuckDB SQL (CTEs), 47 Data Contract checks, row reconciliation, and
  engineered ratios that keep undefined values as NaN.
- **Train:** a leakage-safe split, train-only preprocessing in a scikit-learn Pipeline,
  and a majority baseline vs logistic regression vs gradient boosting. The model and
  threshold are tuned on validation; the test set is scored once.
- **Test:** 11 pytest tests covering the contract, leakage defences and an end-to-end
  scoring smoke test.
- **Dashboard:** a 4-tab Streamlit app (data health, exploration, model and threshold lab,
  live scoring).

| Result (test set, n = 294) | PR-AUC | ROC-AUC | Recall | Precision |
|---|---|---|---|---|
| Majority baseline | 0.160 | 0.500 | 0.00 | 0.00 |
| **Logistic regression (selected)** | **0.584** | **0.782** | **0.70** | **0.43** |

## Quickstart (3 commands, run from the repository root)

```bash
python -m pip install -r requirements.txt
python src/prepare.py && python src/train.py && python -m pytest
python -m streamlit run app.py
```

> **Windows PowerShell 5.1** does not support `&&`. Use `;` instead:
> `python src/prepare.py; python src/train.py; python -m pytest`.
> The `python -m` form is deliberate. On Windows machines with Smart App Control or
> another Application Control policy, the `pytest.exe` and `streamlit.exe` launchers that
> pip creates can be blocked. Running them through `python -m` avoids that.

A virtual environment is recommended first:
`python -m venv .venv`, then activate it: `.venv\Scripts\activate` (Windows) or
`source .venv/bin/activate` (macOS/Linux).
Tested with Python 3.13. All paths are relative to the repository root (`src/config.py`),
so nothing needs editing after cloning.

## Repository layout

```
├── README.md              this file
├── SYSTEM_CARD.md         intended use, validation, subgroup failures, drift, refused uses
├── DATA_CONTRACT.md       grain, keys, dtypes, ranges, missing-value rules, provenance
├── requirements.txt       pinned dependencies
├── pytest.ini
├── data/raw/              WA_Fn-UseC_-HR-Employee-Attrition.csv (raw, untouched, 227 KB)
├── src/
│   ├── config.py          paths, schema, feature lists, seed, decision costs
│   ├── prepare.py         contract checks + DuckDB SQL feature pipeline
│   ├── features.py        Python mirror of the SQL features, used at scoring time
│   └── train.py           split, model comparison, threshold tuning, artifact + log
├── tests/test_pipeline.py 11 tests: contract, leakage, smoke
├── outputs/               generated: features.parquet, prep_report.json, splits.json,
│                          model_bundle.joblib, predictions.parquet, experiment_log.json
├── app.py                 4-tab Streamlit dashboard
└── powerbi/               supplementary Power BI version of the descriptive dashboard
```

## Pipeline details

| Step | What happens | Output |
|---|---|---|
| `src/prepare.py` | Reads the CSV with the dtypes the contract declares. Runs 47 checks (columns, unique key, ranges, categories, sentinel zeros, cross-field logic) and stops if any fail. A CTE chain validates rows, drops 3 constant columns, encodes the label, adds ratio features with `NULLIF` (NaN, not 0) and adds readable bands. Logs `raw → validated → feature` row counts. | `features.parquet`, `prep_report.json` |
| `src/train.py` | 60/20/20 split, stratified on the label and disjoint by `EmployeeNumber` (one row per employee; there are no dates, so a chronological split doesn't apply). Imputation, scaling and one-hot encoding run inside the Pipeline and are fitted on train only. 9 candidates share the same preprocessing. The best family is picked by validation PR-AUC, and the threshold by lowest expected cost on validation (missed leaver = 5, false alarm = 1). The frozen model is scored on test once. | `model_bundle.joblib`, `predictions.parquet`, `splits.json`, `experiment_log.json` (timestamp, params, split, val/test metrics, data hashes) |
| `python -m pytest` | Contract passes on real data **and fails on corrupted data**; schema, key and row reconciliation; undefined ratios stay NaN; Python features equal SQL features; preparation is deterministic; splits are disjoint and stratified; scaler and imputer statistics equal **train-only** statistics; model beats baseline; log structure; saved model scores rows with missing values and unseen categories into [0, 1]. | pass/fail |

## Dashboard (`python -m streamlit run app.py`)

1. **Data health:** source, grain, file hash, row reconciliation, missingness by column
   and department, all 47 contract checks with pass/fail.
2. **Explore:** filters (department, role, gender, age group, overtime). KPIs show their
   denominators. Attrition by any of 12 dimensions, compared with the company average,
   plus overtime × marital status, the tenure curve and income for leavers vs stayers.
   All axes start at zero.
3. **Model lab:** baseline vs models on validation and test, a threshold slider
   (precision, recall, flagged count, cost), the confusion matrix, precision/recall/cost
   curves, a subgroup error audit and the model coefficients.
4. **Live scoring:** a form or CSV upload scored by the **saved** model (it never
   retrains). It warns about missing, out-of-range and unseen inputs, shows the decision
   label, and shows the System Card caveats.

## Supplementary: Power BI dashboard
`powerbi/HR_Attrition_Dashboard.pbip` is a 3-page Power BI report (Overview, Drivers,
Insights) built on the same CSV; `HR_Attrition_Dashboard.pdf` is its export. Power BI is
Windows-only, so the Streamlit app is the main deliverable. To open the report on another
machine, update the `CsvPath` parameter (Transform data > Edit parameters). See
`powerbi/POWERBI_README.txt`.

## Team contributions

| Member | Registration no. | Contributions |
|---|---|---|
| Saad Ali | 583625 | Data Contract (`DATA_CONTRACT.md`), contract checks and DuckDB SQL feature pipeline (`src/prepare.py`, `src/features.py`), data and schema tests (contract, reconciliation, NaN preservation, SQL/Python parity, determinism) |
| Lt Talha Ahmed | 624590 | Leakage-safe training (`src/train.py`): split design, train-only preprocessing pipeline, model comparison, threshold tuning, experiment log; leakage and smoke tests; System Card (`SYSTEM_CARD.md`) |
| Lt Ali Haider | 624591 | Streamlit dashboard (`app.py`, all 4 tabs), Power BI report (`powerbi/`), README, reproducibility checks (clean-environment rerun) |

## AI usage
An AI coding assistant (Claude Code, Anthropic) was used to draft and refactor parts of
the pipeline scripts, tests, Streamlit layout and documentation. The team reviewed and ran
all code, checked every reported metric against the generated `outputs/` files, and can
explain each transform, test and design choice. Edit this section to state precisely what
each member used AI for, as the course policy requires.

## Limitations
The data is fictional and single-snapshot (see SYSTEM_CARD.md and DATA_CONTRACT.md).
Results show associations, not causes.
