import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

GOOD = {
    "Gender": "Male", "Married": "Yes", "Dependents": "1", "Education": "Graduate",
    "Self_Employed": "No", "ApplicantIncome": 5000, "CoapplicantIncome": 1500,
    "LoanAmount": 130, "Loan_Amount_Term": 360, "Credit_History": 1, "Property_Area": "Urban",
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_good_credit_is_approved():
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    assert r.json()["decision"] == "Approved"


def test_bad_credit_is_not_approved():
    r = client.post("/predict", json={**GOOD, "Credit_History": 0})
    assert r.status_code == 200
    assert r.json()["decision"] == "Not Approved"


def test_invalid_input_is_rejected():
    r = client.post("/predict", json={**GOOD, "LoanAmount": -5})
    assert r.status_code == 422
