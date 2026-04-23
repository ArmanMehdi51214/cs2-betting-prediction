from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.inference.predictor import get_predictor


app = FastAPI(title="CS2 Betting Prediction API", version="0.1.0")

predictor = get_predictor()


class PredictRequest(BaseModel):
    team1: str
    team2: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictRequest):
    try:
        result = predictor.predict_match(request.team1, request.team2)
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")