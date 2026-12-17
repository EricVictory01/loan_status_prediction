"""
features.py
-----------
Shared feature engineering + preprocessing code.

This file is used by BOTH the training notebook and the FastAPI backend,
so the exact same transformations run at training time and at prediction time.
(It must live in the backend folder so the saved model can be loaded there.)
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Columns the model expects from the user (the raw application form)
RAW_COLUMNS = [
    "Gender", "Married", "Dependents", "Education", "Self_Employed",
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
    "Loan_Amount_Term", "Credit_History", "Property_Area",
]

# Columns fed to the model after feature engineering
NUMERIC_FEATURES = [
    "Dependents", "LoanAmount_log", "Loan_Amount_Term",
    "TotalIncome_log", "EMI", "Balance_Income",
]
BINARY_FEATURES = ["Credit_History"]
CATEGORICAL_FEATURES = ["Gender", "Married", "Education", "Self_Employed", "Property_Area"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create new, more useful columns from the raw application data."""
    df = df.copy()

    # "3+" dependents -> 3, then make the column numeric
    df["Dependents"] = pd.to_numeric(df["Dependents"].replace("3+", 3), errors="coerce")

    # Total household income
    df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]

    # Log transforms reduce the heavy right-skew in income and loan amount
    df["LoanAmount_log"] = np.log1p(df["LoanAmount"])
    df["TotalIncome_log"] = np.log1p(df["TotalIncome"])

    # EMI = estimated monthly instalment (LoanAmount is in thousands)
    term = df["Loan_Amount_Term"].replace(0, np.nan)
    df["EMI"] = (df["LoanAmount"] * 1000) / term

    # Income left after paying the instalment
    df["Balance_Income"] = df["TotalIncome"] - df["EMI"]

    return df


def build_preprocessor() -> ColumnTransformer:
    """Imputation (missing values) + scaling + one-hot encoding."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    binary_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("bin", binary_pipe, BINARY_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
