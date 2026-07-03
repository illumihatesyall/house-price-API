import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

model = None
scaler = None
feature_names = None
cached_importances = None

API_KEY = os.getenv("HOUSE_API_KEY")
if not API_KEY:
    API_KEY = secrets.token_urlhex(32)
    logger.warning("No HOUSE_API_KEY set — generated random key: %s", API_KEY)

limiter = Limiter(key_func=get_remote_address)


def verify_api_key(request: Request):
    key = request.headers.get("X-API-Key")
    if not key or key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return key


def load_model_artifacts():
    global model, scaler, feature_names, cached_importances
    try:
        model = joblib.load(MODELS_DIR / "model.pkl")
        scaler = joblib.load(MODELS_DIR / "scaler.pkl")
        feature_names = joblib.load(MODELS_DIR / "feature_names.pkl")
        if hasattr(model, "feature_importances_"):
            cached_importances = {
                name: round(imp, 4)
                for name, imp in sorted(
                    zip(feature_names, model.feature_importances_),
                    key=lambda x: -x[1],
                )
            }
        logger.info("Model artifacts loaded successfully")
    except Exception as e:
        logger.critical("Failed to load model artifacts: %s", e)
        raise


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model_artifacts()
    yield


app = FastAPI(
    title="House Price Prediction API",
    description="Predict median house values using the California Housing dataset.",
    version="1.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

cors_origins = os.getenv("CORS_ORIGINS", "*")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if cors_origins == "*" else cors_origins.split(","),
    allow_credentials=cors_origins != "*",
    allow_methods=["*"],
    allow_headers=["*"],
)


class HouseFeatures(BaseModel):
    MedInc: float = Field(..., ge=0.5, le=15.0, description="Median income in block group ($10,000)")
    HouseAge: float = Field(..., ge=1.0, le=52.0, description="Median house age (years)")
    AveRooms: float = Field(..., ge=0.5, le=35.0, description="Average rooms per household")
    AveBedrms: float = Field(..., ge=0.1, le=10.0, description="Average bedrooms per household")
    Population: float = Field(..., ge=3.0, le=36000.0, description="Block group population")
    AveOccup: float = Field(..., ge=0.5, le=1250.0, description="Average household members")
    Latitude: float = Field(..., ge=32.5, le=42.0, description="Block group latitude")
    Longitude: float = Field(..., ge=-124.5, le=-114.0, description="Block group longitude")


class PredictionOut(BaseModel):
    predicted_price: float = Field(..., description="Predicted median house value in USD")
    feature_importances: dict[str, float] | None = None
    model_version: str = "1.0.0"


@app.get("/")
def root():
    return {
        "message": "House Price Prediction API",
        "docs": "/docs",
        "endpoints": {
            "POST /predict": "Predict median house value from features",
            "GET /features": "List expected feature names and descriptions",
            "GET /health": "Health check",
        },
    }


@app.get("/health")
def health():
    return {
        "status": "healthy" if model is not None else "unhealthy",
        "model_loaded": model is not None,
    }


@app.get("/features")
def get_features():
    return {
        "features": [
            {"name": "MedInc", "description": "Median income in block group ($10,000)", "range": [0.5, 15.0]},
            {"name": "HouseAge", "description": "Median house age (years)", "range": [1, 52]},
            {"name": "AveRooms", "description": "Average rooms per household", "range": [0.5, 35]},
            {"name": "AveBedrms", "description": "Average bedrooms per household", "range": [0.1, 10]},
            {"name": "Population", "description": "Block group population", "range": [3, 36000]},
            {"name": "AveOccup", "description": "Average household members", "range": [0.5, 1250]},
            {"name": "Latitude", "description": "Latitude", "range": [32.5, 42.0]},
            {"name": "Longitude", "description": "Longitude", "range": [-124.5, -114.0]},
        ],
        "target": "Median house value in USD (MedHouseVal)",
    }


@app.post("/predict", response_model=PredictionOut)
@limiter.limit("100/minute")
def predict(request: Request, features: HouseFeatures, api_key: str = Depends(verify_api_key)):
    if model is None or scaler is None or feature_names is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        input_df = pd.DataFrame([features.model_dump()])[feature_names]
        input_scaled = scaler.transform(input_df)
        pred = float(model.predict(input_scaled)[0])
        price_usd = round(pred * 100000, 2)
        logger.info("Prediction: price=%.2f", price_usd)
        return PredictionOut(
            predicted_price=price_usd,
            feature_importances=cached_importances,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.app:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("RELOAD", "false").lower() == "true",
    )
