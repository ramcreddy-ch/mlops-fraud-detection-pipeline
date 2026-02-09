"""
Fraud Detection Model Serving API

FastAPI-based model server with Prometheus metrics.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import numpy as np
from datetime import datetime
from pathlib import Path
import logging
import joblib
import time

from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(
    title="Fraud Detection API",
    description="Real-time fraud detection service",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus metrics
PREDICTIONS_TOTAL = Counter(
    "fraud_predictions_total",
    "Total number of predictions made",
    ["result"]
)

FRAUD_DETECTIONS = Counter(
    "fraud_detections_total", 
    "Total fraud cases detected"
)

PREDICTION_LATENCY = Histogram(
    "prediction_latency_seconds",
    "Time taken for prediction",
    buckets=[0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0]
)

# Load model
MODEL_PATH = Path("data/sample")
try:
    model = joblib.load(MODEL_PATH / "fraud_model.joblib")
    scaler = joblib.load(MODEL_PATH / "scaler.joblib")
    logger.info("Model loaded successfully")
except Exception as e:
    logger.warning(f"Model not found, using demo mode: {e}")
    model = None
    scaler = None


# Request/Response models
class TransactionRequest(BaseModel):
    """Input transaction for fraud prediction."""
    transaction_id: str
    customer_id: str
    amount: float
    merchant_category: Optional[str] = "unknown"
    hour_of_day: Optional[int] = None
    day_of_week: Optional[int] = None
    is_weekend: Optional[bool] = None
    is_online: Optional[bool] = False
    latitude: Optional[float] = 0.0
    longitude: Optional[float] = 0.0


class PredictionResponse(BaseModel):
    """Fraud prediction response."""
    transaction_id: str
    is_fraud: bool
    fraud_probability: float
    risk_level: str
    features_used: dict
    latency_ms: float
    timestamp: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    timestamp: str


# Merchant risk mapping
MERCHANT_RISK = {
    "groceries": 0.01,
    "gas_station": 0.02,
    "restaurant": 0.02,
    "online_retail": 0.05,
    "electronics": 0.08,
    "luxury_goods": 0.10,
    "travel": 0.06,
    "entertainment": 0.03,
    "atm_withdrawal": 0.04,
    "wire_transfer": 0.15,
}


def prepare_features(request: TransactionRequest) -> np.ndarray:
    """Prepare input features for model."""
    now = datetime.now()
    
    features = [
        request.amount,
        (request.amount - 100) / 50,  # Simplified z-score
        request.amount / 100,  # Ratio to average
        request.hour_of_day if request.hour_of_day is not None else now.hour,
        request.day_of_week if request.day_of_week is not None else now.weekday(),
        1 if request.is_weekend else (1 if now.weekday() >= 5 else 0),
        1 if (request.hour_of_day or now.hour) in [0,1,2,3,4,5,22,23] else 0,
        1,  # velocity_1h (simplified)
        5,  # velocity_24h (simplified)
        0,  # distance_from_home (simplified)
        MERCHANT_RISK.get(request.merchant_category, 0.05),
        1 if request.is_online else 0,
        50,  # customer_transaction_count (simplified)
        100,  # customer_avg_amount (simplified)
    ]
    
    return np.array(features).reshape(1, -1)


@app.get("/", tags=["Root"])
async def root():
    """API information."""
    return {
        "name": "Fraud Detection API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict (POST)",
            "metrics": "/metrics",
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        timestamp=datetime.now().isoformat(),
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: TransactionRequest):
    """
    Predict fraud probability for a transaction.
    
    Returns fraud probability and risk level.
    """
    start_time = time.time()
    
    try:
        # Prepare features
        features = prepare_features(request)
        
        if model is not None and scaler is not None:
            # Scale and predict
            features_scaled = scaler.transform(features)
            probability = float(model.predict_proba(features_scaled)[0, 1])
            is_fraud = probability > 0.5
        else:
            # Demo mode - simple rule-based
            probability = 0.1
            if request.amount > 1000:
                probability += 0.3
            if request.merchant_category in ["luxury_goods", "wire_transfer"]:
                probability += 0.2
            if request.hour_of_day and request.hour_of_day < 6:
                probability += 0.1
            is_fraud = probability > 0.5
        
        # Determine risk level
        if probability < 0.2:
            risk_level = "LOW"
        elif probability < 0.5:
            risk_level = "MEDIUM"
        elif probability < 0.8:
            risk_level = "HIGH"
        else:
            risk_level = "CRITICAL"
        
        latency_ms = (time.time() - start_time) * 1000
        
        # Update metrics
        PREDICTIONS_TOTAL.labels(result="fraud" if is_fraud else "legitimate").inc()
        PREDICTION_LATENCY.observe(latency_ms / 1000)
        if is_fraud:
            FRAUD_DETECTIONS.inc()
        
        return PredictionResponse(
            transaction_id=request.transaction_id,
            is_fraud=is_fraud,
            fraud_probability=round(probability, 4),
            risk_level=risk_level,
            features_used={
                "amount": request.amount,
                "merchant_category": request.merchant_category,
                "is_online": request.is_online,
            },
            latency_ms=round(latency_ms, 2),
            timestamp=datetime.now().isoformat(),
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics", tags=["Monitoring"])
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )


@app.post("/batch_predict", tags=["Prediction"])
async def batch_predict(transactions: list[TransactionRequest]):
    """Predict fraud for multiple transactions."""
    results = []
    for txn in transactions:
        result = await predict(txn)
        results.append(result)
    return {"predictions": results, "count": len(results)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
