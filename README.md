**Live demo:**[(https://loanstatusprediction-dezbfne7rx4fljuoqfgiqi.streamlit.app/) | **API:** [Render backend] (https://loan-status-prediction-4ckg.onrender.com/docs)


# Loan Status Prediction

A machine learning project that predicts whether a loan application is likely to be **approved** or **not approved** from applicant, loan, credit-history, and property-area information.

The repository contains a Jupyter notebook that walks through the complete workflow: loading the training data, cleaning and engineering features, training and comparing three classifiers (Logistic Regression, Decision Tree, Random Forest), evaluating them, saving the best model, and running a sample prediction. The saved model is served by a **FastAPI backend** and used through a **Streamlit frontend**.

## Table of Contents

- [Project Overview](#project-overview)
- [Repository Structure](#repository-structure)
- [Dataset](#dataset)
- [Machine Learning Workflow](#machine-learning-workflow)
- [Results](#results)
- [Model Artifacts](#model-artifacts)
- [Getting Started](#getting-started)
- [Running the Notebook](#running-the-notebook)
- [Running the Backend (FastAPI)](#running-the-backend-fastapi)
- [Running the Frontend (Streamlit)](#running-the-frontend-streamlit)
- [Using the Saved Model](#using-the-saved-model)
- [Input Schema](#input-schema)
- [Deployment](#deployment)
- [Important Notes and Limitations](#important-notes-and-limitations)
- [Future Improvements](#future-improvements)

## Project Overview

Loan approval decisions are commonly influenced by demographic details, income, loan amount, repayment term, credit history, and property location. This project uses these fields to train a binary classification model that predicts the target variable `Loan_Status`:

- `Y` / `1`: loan is approved
- `N` / `0`: loan is not approved

The models are trained in `loan_status_prediction.ipynb`. The notebook also includes exploratory data analysis and visualizations that compare loan status against features such as credit history, education, marital status, and property area.

The project is split into two parts:

```text
 User ──► Streamlit frontend ──HTTP POST /predict──► FastAPI backend ──► loan_status_model.pkl
          (frontend/app.py)                           (backend/main.py)
```

The frontend only collects inputs and shows the decision. All predictions come from the backend.

## Repository Structure

```text
loan_status_prediction/
├── README.md
├── requirements.txt
├── loan_status_prediction.ipynb
├── loan_status_model.pkl
├── loan_status_model_columns.json
├── loan_status_model_metrics.json
├── sample_data/
│   └── train_u6lujuX_CVtuZ9i.csv
├── backend/
│   ├── main.py
│   ├── schemas.py
│   ├── features.py
│   ├── requirements.txt
│   └── tests/
│       └── test_api.py
├── frontend/
│   ├── app.py
│   ├── requirements.txt
│   └── .streamlit/
│       └── secrets.toml.example
└── docs/
    ├── TECHNICAL_DOCUMENTATION.md
    └── figures/
```

| Path | Description |
| --- | --- |
| `loan_status_prediction.ipynb` | Main notebook containing data preparation, EDA, feature engineering, model training and tuning, evaluation, persistence, and sample inference code. |
| `sample_data/train_u6lujuX_CVtuZ9i.csv` | Training dataset used by the notebook. |
| `loan_status_model.pkl` | Serialized trained model (a full scikit-learn pipeline: feature engineering, preprocessing, and the best classifier). |
| `loan_status_model_columns.json` | The input columns the model expects, in order (plain JSON). |
| `loan_status_model_metrics.json` | Evaluation metrics for all three models and the selected model's parameters. |
| `backend/main.py` | FastAPI app with `/predict`, `/health`, and `/model-info` endpoints. |
| `backend/schemas.py` | Request and response validation (Pydantic). |
| `backend/features.py` | Feature engineering and preprocessing code shared by the notebook and the API. |
| `backend/tests/test_api.py` | Automated API tests. |
| `frontend/app.py` | Streamlit user interface. |
| `docs/TECHNICAL_DOCUMENTATION.md` | Full technical documentation. |
| `docs/figures/` | Charts produced by the notebook. |
| `README.md` | Project documentation. |

## Dataset

The included dataset contains **614 loan applications** with **13 columns**. The prediction target is `Loan_Status`. It is the Kaggle Loan Prediction dataset (originally from Analytics Vidhya).

### Columns

| Column | Type | Description |
| --- | --- | --- |
| `Loan_ID` | Identifier | Unique loan application ID. Dropped before model training. |
| `Gender` | Categorical | Applicant gender: `Male` or `Female`. |
| `Married` | Categorical | Whether the applicant is married: `Yes` or `No`. |
| `Dependents` | Categorical / numeric-like | Number of dependents: `0`, `1`, `2`, or `3+`. |
| `Education` | Categorical | Applicant education level: `Graduate` or `Not Graduate`. |
| `Self_Employed` | Categorical | Whether the applicant is self-employed: `Yes` or `No`. |
| `ApplicantIncome` | Numeric | Applicant monthly income. |
| `CoapplicantIncome` | Numeric | Co-applicant monthly income. |
| `LoanAmount` | Numeric | Requested loan amount, in thousands. |
| `Loan_Amount_Term` | Numeric | Loan repayment term, in months. |
| `Credit_History` | Numeric / binary | Whether the applicant meets credit guidelines: `1.0` or `0.0`. |
| `Property_Area` | Categorical | Property location category: `Rural`, `Semiurban`, or `Urban`. |
| `Loan_Status` | Target | Approval outcome: `Y` or `N`. |

### Target Distribution

The raw dataset contains:

- `Y`: 422 approved applications
- `N`: 192 rejected applications

## Machine Learning Workflow

The notebook follows these steps:

1. **Import dependencies**
   - Uses `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, and `joblib`.
2. **Load the dataset**
   - Reads `sample_data/train_u6lujuX_CVtuZ9i.csv` into a pandas DataFrame.
3. **Explore the data**
   - Checks shape, data types, summary statistics, missing values, duplicates, and sample rows.
4. **Clean the data**
   - Drops `Loan_ID` and maps `Loan_Status` from `N`/`Y` to `0`/`1`.
   - Missing values are **imputed** (median for numbers, most frequent value for categories) inside the pipeline, so no rows are lost and nothing leaks from the test set.
5. **Exploratory data analysis**
   - Target balance, distributions, box plots, approval rate by category, and a correlation heatmap.
6. **Engineer features**
   - `TotalIncome`, `LoanAmount_log`, `TotalIncome_log`, `EMI`, and `Balance_Income`; `Dependents` `3+` becomes `3`.
7. **Split data**
   - 80/20 train/test split using stratified sampling.
8. **Build the preprocessing pipeline**
   - Imputation, `StandardScaler` for numeric features, and `OneHotEncoder` for categorical features.
9. **Train and compare models**
   - Logistic Regression, Decision Tree, and Random Forest, compared with 5-fold cross-validation.
10. **Tune hyperparameters**
    - `GridSearchCV` with F1 as the scoring metric.
11. **Evaluate models**
    - Train and test accuracy, precision, recall, F1-score, and confusion matrices.
12. **Persist model artifacts**
    - Saves the best pipeline, the expected input columns, and the metrics.
13. **Run sample prediction**
    - Defines `predict_loan_status` for single-applicant prediction.

## Results

Models were tuned with 5-fold cross-validation on the training set (491 rows) and evaluated on a held-out test set (123 rows). Precision, recall, and F1 are for the **Approved** class.

| Model | Train Accuracy | Test Accuracy | Precision | Recall | F1-score |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.7984 | 0.8537 | 0.8317 | 0.9882 | 0.9032 |
| Decision Tree | 0.7984 | 0.8537 | 0.8317 | 0.9882 | 0.9032 |
| Random Forest | 0.8187 | 0.8537 | 0.8384 | 0.9765 | 0.9022 |

The model with the best cross-validated F1 (a shallow Decision Tree) is the one saved. All three models perform almost identically because `Credit_History` dominates the prediction. Confusion matrix of the selected model on the test set:

| | Predicted Not Approved | Predicted Approved |
| --- | --- | --- |
| **Actually Not Approved** | 21 | 17 |
| **Actually Approved** | 1 | 84 |

See `docs/TECHNICAL_DOCUMENTATION.md` for the full discussion.

![Model comparison](docs/figures/model_comparison.png)

## Model Artifacts

The repository includes three generated artifacts in the project root:

- `loan_status_model.pkl`: the trained scikit-learn pipeline.
- `loan_status_model_columns.json`: the input columns used during training.
- `loan_status_model_metrics.json`: evaluation metrics and the selected model's parameters.

The column order matters because the model expects input data in the same order used during training. The pipeline performs feature engineering and preprocessing itself, so it accepts raw applicant values (for example `"Male"`, `"Graduate"`) with no manual encoding.

## Getting Started

### Prerequisites

Use Python 3.10+ and install the required packages:

```bash
pip install -r requirements.txt
```

If you prefer an isolated environment:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac / Linux
pip install -r requirements.txt
```

## Running the Notebook

Start Jupyter from the repository root, or open the notebook in VS Code and choose **Run All**:

```bash
jupyter notebook loan_status_prediction.ipynb
```

Then run the notebook cells from top to bottom. The notebook will:

1. Load the CSV from `sample_data/`.
2. Clean, explore, and transform the data.
3. Train and tune the three models.
4. Print training and test accuracy, precision, recall, and F1-score.
5. Save the model artifacts to the repository root.
6. Demonstrate a sample prediction.

Re-running the notebook on your own machine regenerates `loan_status_model.pkl` with your scikit-learn version, which avoids version-mismatch warnings.

## Running the Backend (FastAPI)

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://127.0.0.1:8000/docs to try the API in your browser.

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/health` | Is the API up and the model loaded? |
| GET | `/model-info` | Selected model and evaluation metrics |
| POST | `/predict` | Returns the decision for one applicant |

Example request and response:

```json
POST /predict
{
  "Gender": "Male", "Married": "Yes", "Dependents": "1",
  "Education": "Graduate", "Self_Employed": "No",
  "ApplicantIncome": 5000, "CoapplicantIncome": 1500,
  "LoanAmount": 130, "Loan_Amount_Term": 360,
  "Credit_History": 1, "Property_Area": "Urban"
}
```
```json
{ "decision": "Approved", "approved": true, "approval_probability": 0.8107 }
```

Run the automated tests from the `backend` folder with `pytest`.

## Running the Frontend (Streamlit)

With the backend running, open a second terminal:

```bash
cd frontend
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501 and talks to the backend at `http://127.0.0.1:8000` by default. To point it at a hosted backend, set the `BACKEND_URL` secret or environment variable (see `frontend/.streamlit/secrets.toml.example`).

## Using the Saved Model

The notebook includes a `predict_loan_status` helper. The same approach can be used in a standalone script from the repository root:

```python
import json
import joblib
import pandas as pd

import sys
sys.path.append("backend")        # lets joblib find the shared feature code

model = joblib.load("loan_status_model.pkl")
columns = json.load(open("loan_status_model_columns.json"))

applicant = {
    "Gender": "Male",
    "Married": "Yes",
    "Dependents": "0",
    "Education": "Graduate",
    "Self_Employed": "No",
    "ApplicantIncome": 4583,
    "CoapplicantIncome": 1508.0,
    "LoanAmount": 128.0,
    "Loan_Amount_Term": 360.0,
    "Credit_History": 1.0,
    "Property_Area": "Urban",
}

input_df = pd.DataFrame([applicant])[columns]
prediction = model.predict(input_df)[0]

print("Approved" if prediction == 1 else "Not Approved")
```

## Input Schema

When using the trained model, provide all required features except `Loan_ID` and `Loan_Status`.

| Field | Accepted Example Values |
| --- | --- |
| `Gender` | `Male`, `Female` |
| `Married` | `Yes`, `No` |
| `Dependents` | `0`, `1`, `2`, `3+` |
| `Education` | `Graduate`, `Not Graduate` |
| `Self_Employed` | `Yes`, `No` |
| `ApplicantIncome` | Numeric value, for example `4583` |
| `CoapplicantIncome` | Numeric value, for example `1508.0` |
| `LoanAmount` | Numeric value in thousands, for example `128.0` |
| `Loan_Amount_Term` | Numeric value in months, for example `360.0` |
| `Credit_History` | `1` or `0` |
| `Property_Area` | `Rural`, `Semiurban`, `Urban` |

## Deployment

**Backend on Render**
- New Web Service, connect this repository, and leave **Root Directory** empty (the backend reads the model from the repository root).
- **Build command:** `pip install -r backend/requirements.txt`
- **Start command:** `cd backend && uvicorn main:app --host 0.0.0.0 --port $PORT`

**Frontend on Streamlit Community Cloud**
- New app, choose this repository, and set **Main file path** to `frontend/app.py`.
- Under **Settings → Secrets**, add: `BACKEND_URL = "https://your-backend-name.onrender.com"`

Free Render services sleep when idle, so the first request can take up to a minute.

## Important Notes and Limitations

- This project is intended for learning and demonstration purposes.
- The model is trained on a small dataset (614 rows) and should not be used as-is for real lending decisions.
- All three models score almost the same, and the selected shallow Decision Tree behaves close to a credit-history rule.
- The model approves too easily: 17 of the 38 applicants who should have been rejected were approved in the test set.
- The dataset includes gender and marital status. A real credit system must be checked for fairness and should not rely on protected attributes.
- Explainability, regulatory compliance, data privacy, and model monitoring are essential for real-world lending and are outside the scope of this project.

## Future Improvements

- Add `class_weight="balanced"` or a custom decision threshold to reduce wrong approvals.
- Add ROC-AUC and SHAP explanations.
- Try gradient boosting and calibrated models.
- Add a risk score alongside the Approved / Not Approved decision.
- Store predictions in a database and add monitoring.
- Package the backend and frontend with Docker.

## Author

Eric Victory Onyinyechi, Computer Science, University of Nigeria, Nsukka
GitHub: [EricVictory01](https://github.com/EricVictory01)

## License

No license file is currently included. Add a license before distributing or reusing this project publicly.
