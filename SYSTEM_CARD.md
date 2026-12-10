# System / Model Card: Employee Attrition Risk Scorer

**Model:** logistic regression (C = 0.01, class-balanced), inside a scikit-learn Pipeline
with median/mode imputation, standard scaling and one-hot encoding. It was chosen over
gradient boosting and a majority-class baseline on validation PR-AUC.
**Artifact:** `outputs/model_bundle.joblib`. **Decision threshold:** 0.55, set on
validation to minimise expected cost.

## Intended use and users
- **Users:** HR business partners and people managers.
- **Use:** rank employees for **supportive** retention conversations (workload, career
  path, pay review). Use it alongside the explore view to find teams with structural risk,
  such as chronic overtime.
- **Output:** a risk score from 0 to 1 and a label, "Flag: offer retention conversation" or
  "No action". It is decision support. A human always decides.

## Data coverage and known biases
- 1,470 **fictional** employees from IBM sample data: one company, three departments, one
  snapshot, no dates. Overall attrition is 16.1%.
- No time dimension, so the model cannot learn trends or seasonality. "Left" has no date
  and no reason (resigned, fired or retired look the same).
- Small groups: Human Resources (63 employees, 12 leavers) and age 55+ (69 employees,
  11 leavers). Estimates for these groups are unstable.
- Contains protected or sensitive attributes (Gender, MaritalStatus, Age). They are kept so
  that their effect can be audited. MaritalStatus is a strong predictor, which is a fairness
  concern (see the ethical risks below).

## Validation protocol
- 60/20/20 split: train 882, validation 294, test 294. Stratified on the label and
  disjoint by `EmployeeNumber` (tested: no employee appears in two splits).
- All preprocessing is fitted on train only (tested against the train-only statistics).
- Model family, hyperparameters and threshold were all chosen on validation. The frozen
  model was scored on test once.

| Test set (n = 294, 47 leavers) | PR-AUC | ROC-AUC | Precision | Recall | Expected cost* |
|---|---|---|---|---|---|
| Majority baseline | 0.160 | 0.500 | 0 | 0 | 235 |
| Gradient boosting | 0.545 | 0.777 | 0.36 | 0.66 | 135 |
| **Logistic regression (selected)** | **0.584** | **0.782** | **0.43** | **0.70** | **113** |

\*Expected cost = 5 × missed leavers + 1 × false alarms. This assumes losing an employee
costs about 5× an unnecessary conversation. Adjust it with the threshold lab in tab 3.

## Subgroup failure modes (test set, threshold 0.55)
| Group | Leavers | Recall | False-positive rate | Reading |
|---|---|---|---|---|
| OverTime = Yes / No | 24 / 23 | 83% / 57% | 36% / 12% | Overtime staff are over-flagged. Leavers without overtime are often missed. |
| Single / Married | 24 / 17 | 88% / 47% | 33% / 10% | Married leavers are missed about half the time. Single staff are over-flagged. |
| Age 18–24 / 45–54 / 55+ | 9 / 3 / 2 | 100% / 33% / 0% | 33% / 13% / 0% | The model is weak for older employees, and the counts are too small to trust. |
| Sales / R&D | 16 / 30 | 100% / 57% | 27% / 15% | R&D leavers are under-detected. |
| Female / Male | 19 / 28 | 74% / 68% | 13% / 20% | Small gap. Keep monitoring it. |

The model works best on the classic "young, single, overtime, sales" profile. It misses
quieter leavers: married, older, no overtime, R&D. Don't treat "No action" as "safe".

## Drift and monitoring triggers
Re-validate, and retrain if needed, when any of these happen:
- Monthly attrition rate moves more than 5 points from the training rate of 16.1%.
- The share of a key input category shifts more than 10 points (OverTime = Yes,
  Department, JobLevel 1).
- Numeric inputs fall outside the training ranges. The dashboard already warns about this
  for every input.
- Recall on newly confirmed leavers drops below 0.55, or a subgroup recall gap exceeds
  30 points.
- Any reorganisation, pay-band change or new overtime policy (concept drift).

## Ethical risks
- **Self-fulfilling flags:** a "high risk" label could lead to lower investment in that
  person. Flags must lead to support, never to sanctions.
- **Proxy discrimination:** MaritalStatus, Age and Gender carry signal. Using them to deny
  promotion or pay would be discriminatory and may be unlawful.
- **Privacy:** the inputs include pay and satisfaction survey answers. Restrict access, and
  never show individual scores to peers.
- **False reassurance:** 30% of test leavers were missed.

## Out of scope / refused uses
- ❌ **Hiring, firing, layoff selection, promotion or pay decisions** based on the score.
  The model must not be used to pick who to dismiss or who to "not bother developing".
- ❌ Scoring real employees with this model as-is. It was trained on fictional data. It
  needs retraining and re-validation on the organisation's own data first.
- ❌ Explaining *why* an individual will leave. Coefficients are associations, not causes.
