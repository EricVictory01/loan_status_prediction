"""
Loan Eligibility Predictor: Streamlit frontend.
This file only collects the applicant's details and shows the result.
All predictions come from the FastAPI backend.

Run:  streamlit run app.py
"""
import os

import requests
import streamlit as st

st.set_page_config(page_title="Loan Eligibility Predictor", page_icon="🏦", layout="centered")


def get_backend_url() -> str:
    """Backend URL: Streamlit secret -> environment variable -> local default."""
    try:
        if "BACKEND_URL" in st.secrets:
            return st.secrets["BACKEND_URL"].rstrip("/")
    except Exception:
        pass
    return os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


BACKEND_URL = get_backend_url()

st.title("🏦 Loan Eligibility Predictor")
st.write("Fill in the applicant's details and the machine learning model will decide whether the loan "
         "would be **Approved** or **Not Approved**.")

with st.form("loan_form"):
    st.subheader("Applicant details")
    c1, c2 = st.columns(2)
    gender = c1.selectbox("Gender", ["Male", "Female"])
    married = c2.selectbox("Married", ["Yes", "No"])
    dependents = c1.selectbox("Number of dependents", ["0", "1", "2", "3+"])
    education = c2.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = c1.selectbox("Self employed", ["No", "Yes"])
    property_area = c2.selectbox("Property area", ["Urban", "Semiurban", "Rural"])

    st.subheader("Income and loan")
    c3, c4 = st.columns(2)
    applicant_income = c3.number_input("Applicant monthly income", min_value=0, value=5000, step=500)
    coapplicant_income = c4.number_input("Co-applicant monthly income (0 if none)", min_value=0, value=0, step=500)
    loan_amount = c3.number_input("Loan amount (in thousands)", min_value=1, value=130, step=10,
                                  help="Example: enter 130 for a loan of 130,000.")
    term = c4.selectbox("Loan term (months)", [12, 36, 60, 84, 120, 180, 240, 300, 360, 480], index=8)

    credit = st.radio(
        "Credit history",
        options=[1, 0],
        format_func=lambda v: "Good: meets credit guidelines / repaid past debts" if v == 1
        else "Poor or none: does not meet credit guidelines",
    )

    submitted = st.form_submit_button("Check eligibility", use_container_width=True)

if submitted:
    payload = {
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": float(applicant_income),
        "CoapplicantIncome": float(coapplicant_income),
        "LoanAmount": float(loan_amount),
        "Loan_Amount_Term": float(term),
        "Credit_History": int(credit),
        "Property_Area": property_area,
    }
    try:
        with st.spinner("Contacting the prediction service..."):
            response = requests.post(f"{BACKEND_URL}/predict", json=payload, timeout=60)
        if response.status_code == 200:
            result = response.json()
            if result["approved"]:
                st.success("✅ **Loan Approved**")
            else:
                st.error("❌ **Loan Not Approved**")
        else:
            st.warning(f"The backend rejected the request ({response.status_code}): {response.text}")
    except requests.exceptions.ConnectionError:
        st.error(f"Could not reach the backend at {BACKEND_URL}. Make sure the FastAPI server is running.")
    except requests.exceptions.Timeout:
        st.error("The backend took too long to respond. If it is hosted on a free plan it may be waking up; try again.")

st.divider()
st.caption("Educational project. Predictions come from a model trained on 614 historical applications "
           "and must not be used for real lending decisions.")
