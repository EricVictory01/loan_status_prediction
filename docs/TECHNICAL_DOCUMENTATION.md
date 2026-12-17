# Technical Documentation
**Project:** Intelligent Loan Eligibility and Credit Risk Prediction System
**Task:** Binary classification (Approved / Not Approved)

## 1. Problem statement
Banks must decide quickly and consistently whether to approve a loan. This project learns patterns from 614 historical applications and uses them to predict the outcome for a new applicant.

## 2. System architecture

```
┌──────────────────┐   JSON over HTTP    ┌──────────────────────────┐
│ Streamlit        │ ──────────────────► │ FastAPI backend          │
│ frontend/app.py  │   POST /predict     │ backend/main.py          │
│ (form + result)  │ ◄────────────────── │  ├─ schemas.py (validate)│
└──────────────────┘   decision JSON     │  └─ loan_status_model.pkl│
                                         └──────────────────────────┘
```

- **Frontend** collects inputs and displays the decision. It contains no ML code.
- **Backend** validates the input, runs the saved scikit-learn pipeline and returns the result.
- **Model artifacts** (`loan_status_model.pkl`, `loan_status_model_columns.json`, `loan_status_model_metrics.json`) are saved in the repository root by the notebook.
- **Shared code (`backend/features.py`)** holds the feature engineering and preprocessing used in training and prediction, so both always match.

## 3. Dataset
- **Source:** Loan Prediction dataset (Analytics Vidhya / Kaggle), 614 rows, 13 columns.
- **Target:** `Loan_Status` (Y = Approved, N = Not Approved). 422 approved (68.7%) and 192 not approved (31.3%).

| Feature | Type | Description |
|---|---|---|
| Gender, Married, Education, Self_Employed | Categorical | Applicant background |
| Dependents | Ordinal | 0, 1, 2, 3+ |
| ApplicantIncome, CoapplicantIncome | Numeric | Monthly income |
| LoanAmount | Numeric | Loan amount in thousands |
| Loan_Amount_Term | Numeric | Term in months |
| Credit_History | Binary | 1 = meets credit guidelines |
| Property_Area | Categorical | Urban, Semiurban, Rural |

`Loan_ID` is dropped because it is only an identifier.

## 4. Data cleaning

| Column | Missing | Strategy |
|---|---|---|
| Credit_History | 50 | Most frequent value |
| Self_Employed | 32 | Most frequent value |
| LoanAmount | 22 | Median |
| Dependents | 15 | Most frequent value |
| Loan_Amount_Term | 14 | Median |
| Gender | 13 | Most frequent value |
| Married | 3 | Most frequent value |

Imputation happens **inside the scikit-learn pipeline**, so statistics are learned from the training data only. This prevents data leakage. There were no duplicate rows.

## 5. Exploratory data analysis (key findings)
1. The target is moderately imbalanced (about 69% approved), so accuracy alone is misleading.
2. Income and loan amount are strongly right-skewed, which motivates a log transform.
3. **Credit_History is by far the strongest signal.** Applicants with good credit history are approved far more often.
4. Property area and marital status show smaller effects. Gender and self-employment show little effect.

Charts are in `docs/figures/`.

## 6. Feature engineering

| Feature | Formula | Purpose |
|---|---|---|
| TotalIncome | ApplicantIncome + CoapplicantIncome | Household income |
| LoanAmount_log, TotalIncome_log | log(1 + x) | Reduce skew |
| EMI | LoanAmount × 1000 / Loan_Amount_Term | Estimated monthly repayment |
| Balance_Income | TotalIncome − EMI | Affordability after repayment |
| Dependents | "3+" → 3 | Numeric conversion |

**Scaling and encoding**
- Numeric features: median imputation, then `StandardScaler`.
- Credit_History: most-frequent imputation.
- Categorical features: most-frequent imputation, then `OneHotEncoder` (unknown categories ignored).

Model input has 14 features after preprocessing.

## 7. Modelling

**Split:** 80% train (491 rows), 20% test (123 rows), stratified on the target, `random_state=42`.

**Models:** Logistic Regression, Decision Tree, Random Forest. Each is one `Pipeline`: feature engineering → preprocessing → classifier.

**Tuning:** `GridSearchCV`, 5-fold stratified cross-validation, scoring = F1.

| Model | Best parameters | CV F1 |
|---|---|---|
| Logistic Regression | C = 1 | 0.8688 |
| Decision Tree | max_depth = 2, min_samples_leaf = 20, criterion = gini | 0.8703 |
| Random Forest | n_estimators = 100, max_depth = 5, min_samples_leaf = 1 | 0.8695 |

The final model is chosen using **cross-validation scores only**, so the test set stays unbiased.

## 8. Evaluation

Metrics are for the Approved class on the 123 test applications.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.8537 | 0.8317 | 0.9882 | 0.9032 |
| Decision Tree (selected) | 0.8537 | 0.8317 | 0.9882 | 0.9032 |
| Random Forest | 0.8537 | 0.8384 | 0.9765 | 0.9022 |

**Confusion matrix of the selected model**

| | Predicted Not Approved | Predicted Approved |
|---|---|---|
| **Actually Not Approved** | 21 | 17 |
| **Actually Approved** | 1 | 84 |

**Interpretation**
- The model finds almost every deserving applicant (recall 0.99 for Approved).
- It is weaker at catching bad applications: 17 of 38 not-approved cases were wrongly approved (recall 0.55 for Not Approved). For a lender, these false approvals are the costly mistake.
- All three models score almost the same. The differences between them (under 0.002 in CV F1) are within normal noise, so none is meaningfully better. The Decision Tree wins by a very small margin.
- A depth-2 tree is close to a simple rule built mostly on credit history. This matches the EDA, where Credit_History dominates. Income-based features add little in this dataset.

## 9. Backend API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Health check and model status |
| `GET /model-info` | Best model and metrics (from `metrics.json`) |
| `POST /predict` | Predict for one applicant |

Pydantic validates every request: only allowed category values, non-negative income, positive loan amount and term. Invalid input returns HTTP 422. Four automated tests in `backend/tests/test_api.py` cover health, approval, rejection and validation.

## 10. Frontend
`frontend/app.py` shows a form with dropdowns and number inputs, sends the values to `POST /predict` and displays a green **Loan Approved** or red **Loan Not Approved** message. It handles connection errors and timeouts. The backend address is read from the `BACKEND_URL` secret or environment variable (default `http://127.0.0.1:8000`).

## 11. Limitations and future work
- Small, single-source dataset (614 rows). Results can change with a different split.
- Approvals are over-predicted, as shown by the false approvals above. Using `class_weight="balanced"` or a custom decision threshold could trade some recall for fewer risky approvals.
- Gender and marital status appear in the data. A real system should be checked for **fairness and bias** and should not use protected attributes.
- Possible extensions: SHAP explanations, a risk score, more data, a database of past predictions, Docker deployment.

## 12. Reproducibility
Seed `random_state=42` is used everywhere. Re-run `loan_status_prediction.ipynb` to regenerate the model, metrics and figures.
