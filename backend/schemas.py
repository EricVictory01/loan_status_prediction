"""Request/response models. These validate everything the frontend sends."""
from typing import Literal
from pydantic import BaseModel, Field


class LoanApplication(BaseModel):
    Gender: Literal["Male", "Female"]
    Married: Literal["Yes", "No"]
    Dependents: Literal["0", "1", "2", "3+"]
    Education: Literal["Graduate", "Not Graduate"]
    Self_Employed: Literal["Yes", "No"]
    ApplicantIncome: float = Field(..., ge=0, description="Applicant monthly income")
    CoapplicantIncome: float = Field(..., ge=0, description="Co-applicant monthly income (0 if none)")
    LoanAmount: float = Field(..., gt=0, description="Loan amount in thousands")
    Loan_Amount_Term: float = Field(..., gt=0, description="Repayment term in months")
    Credit_History: Literal[0, 1] = Field(..., description="1 = good credit history, 0 = not")
    Property_Area: Literal["Urban", "Semiurban", "Rural"]

    model_config = {
        "json_schema_extra": {
            "example": {
                "Gender": "Male", "Married": "Yes", "Dependents": "1",
                "Education": "Graduate", "Self_Employed": "No",
                "ApplicantIncome": 5000, "CoapplicantIncome": 1500,
                "LoanAmount": 130, "Loan_Amount_Term": 360,
                "Credit_History": 1, "Property_Area": "Urban",
            }
        }
    }


class PredictionResponse(BaseModel):
    decision: Literal["Approved", "Not Approved"]
    approved: bool
    approval_probability: float
