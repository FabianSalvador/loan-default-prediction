from fastapi import FastAPI
from pydantic import BaseModel

from src.predict import predict

app = FastAPI(
    title="Loan Default API"
)

class LoanRequest(BaseModel):

    Age: int
    Income: float
    LoanAmount: float
    CreditScore: int
    MonthsEmployed: int
    NumCreditLines: int
    InterestRate: float
    LoanTerm: int
    DTIRatio: float

    Education: str
    EmploymentType: str
    MaritalStatus: str

    HasMortgage: str
    HasDependents: str
    LoanPurpose: str
    HasCoSigner: str


@app.get("/")
def health():

    return {
        "status": "healthy"
    }


@app.post("/predict")
def predict_default(
    request: LoanRequest
):

    return predict(
        request.model_dump()
    )