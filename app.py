from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

app = FastAPI(title="SignalForge Fraud Detection API", version="1.0.0")

BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "fraud_model.pkl")
encoder = joblib.load(BASE_DIR / "label_encoder.pkl")

FEATURE_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFlaggedFraud",
]


class TransactionRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "step": 30,
                "type": "TRANSFER",
                "amount": 12000,
                "oldbalanceOrg": 15000,
                "newbalanceOrig": 3000,
                "oldbalanceDest": 500,
                "newbalanceDest": 12500,
                "isFlaggedFraud": 0,
            }
        }
    )

    step: int = Field(..., example=30)
    type: str = Field(..., example="TRANSFER")
    amount: float = Field(..., example=12000.0)
    oldbalanceOrg: float = Field(..., example=15000.0)
    newbalanceOrig: float = Field(..., example=3000.0)
    oldbalanceDest: float = Field(..., example=500.0)
    newbalanceDest: float = Field(..., example=12500.0)
    isFlaggedFraud: int = Field(..., example=0)


class PredictionResponse(BaseModel):
    fraud_probability: float = Field(..., example=0.0198)
    prediction: int = Field(..., example=0)


@app.get("/")
def home():
    return {"message": "SignalForge API Running"}


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: TransactionRequest) -> PredictionResponse:
    payload = transaction.model_dump()
    transaction_type = str(payload["type"]).strip().upper()

    if transaction_type not in encoder.classes_:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported transaction type '{payload['type']}'. "
                f"Expected one of: {list(encoder.classes_)}"
            ),
        )

    payload["type"] = int(encoder.transform([transaction_type])[0])

    df = pd.DataFrame([payload], columns=FEATURE_COLUMNS)
    probability = float(model.predict_proba(df)[0][1])
    prediction = int(model.predict(df)[0])

    return PredictionResponse(
        fraud_probability=round(probability, 4),
        prediction=prediction,
    )
