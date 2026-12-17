"""
Loan Eligibility API (FastAPI)
Run from the backend folder:  uvicorn main:app --reload
Docs (Swagger UI):            http://127.0.0.1:8000/docs
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import features  # noqa: F401  (needed so joblib can find add_features when loading the model)
from schemas import LoanApplication, PredictionResponse

# The trained artifacts live in the repository root (same names as the notebook saves them)
ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "loan_status_model.pkl"
COLUMNS_PATH = ROOT_DIR / "loan_status_model_columns.json"
METRICS_PATH = ROOT_DIR / "loan_status_model_metrics.json"

app = FastAPI(
    title="Loan Eligibility Prediction API",
    description="Predicts whether a loan application will be Approved or Not Approved.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
columns = json.loads(COLUMNS_PATH.read_text()) if COLUMNS_PATH.exists() else features.RAW_COLUMNS


@app.get("/")
def root():
    return {"message": "Loan Eligibility Prediction API is running. See /docs for usage."}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/model-info")
def model_info():
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="loan_status_model_metrics.json not found. Run the notebook first.")
    return json.loads(METRICS_PATH.read_text())


@app.post("/predict", response_model=PredictionResponse)
def predict(application: LoanApplication):
    if model is None:
        raise HTTPException(status_code=503, detail="Model file not found. Run loan_status_prediction.ipynb to create it.")

    data = pd.DataFrame([application.model_dump()])[columns]
    approved = int(model.predict(data)[0]) == 1
    probability = float(model.predict_proba(data)[0][1])

    return PredictionResponse(
        decision="Approved" if approved else "Not Approved",
        approved=approved,
        approval_probability=round(probability, 4),
    )
