import json
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from mp078.cleaning import clean_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"

class JSONFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({
            "level": record.levelname,
            "event": record.getMessage()
        })

logger = logging.getLogger("mp078_api")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JSONFormatter())
logger.addHandler(handler)

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="MP078 Used Two-Wheeler Price Prediction API",
    version="1.0.0"
)

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age_years: float = Field(le=30)
    km_driven: float
    engine_cc: float
    owners: int
    service_records: int = Field(ge=0)
    accidents: int
    brand_tier: str
    city_zone: str

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/predict")
def predict_price(payload: PredictionRequest):
    input_data = pd.DataFrame([payload.model_dump()])
    cleaned_data = clean_features(input_data)
    prediction = float(model.predict(cleaned_data)[0])

    logger.info("prediction_success")

    return {"prediction": prediction}
