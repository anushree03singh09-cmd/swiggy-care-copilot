"""Part F: FastAPI service exposing health, refund-risk scoring, ticket triage, and the agent."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import MODEL_PATHS, RISK_THRESHOLD, predict_one
from src.text import classify_ticket

ACTIVE_MODEL_VERSION = "v2"

app = FastAPI(title="Swiggy Care Copilot API", version="1.0.0")
SESSIONS: dict[str, Memory] = {}


class PredictRiskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(..., min_length=1)
    customer_id: str = Field(..., min_length=1)
    order_date: str = Field(..., min_length=1)
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=1)
    city_tier: str = Field(..., min_length=1)
    cuisine_category: str = Field(..., min_length=1)
    membership_level: str = Field(..., min_length=1)
    payment_mode: str = Field(..., min_length=1)
    weather: str = Field(..., min_length=1)
    items_count: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    delivery_distance_km: float = Field(..., gt=0)
    promised_eta_min: int = Field(..., gt=0)
    actual_delivery_min: int = Field(..., ge=0)
    restaurant_rating: float = Field(..., ge=1.0, le=5.0)
    customer_age: float = Field(..., ge=10.0, le=120.0)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: float = Field(..., gt=0)

    @field_validator("order_id")
    @classmethod
    def validate_order_id(cls, v: str) -> str:
        val = v.strip()
        if len(val) != 9 or not val.startswith("ORD") or not val[3:].isdigit():
            raise ValueError("order_id must match ORD followed by exactly 6 digits")
        return val


class TriageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1)

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be empty or whitespace")
        return v


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)

    @field_validator("message", "session_id")
    @classmethod
    def validate_non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("field must not be empty or whitespace")
        return v.strip()


@app.get("/health")
def health() -> dict[str, Any]:
    artifact = str(MODEL_PATHS.get(ACTIVE_MODEL_VERSION, "models/model_v2.pkl"))
    return {
        "status": "ok",
        "model_version": ACTIVE_MODEL_VERSION,
        "model_artifact": artifact,
        "risk_threshold": RISK_THRESHOLD,
    }


@app.post("/predict-risk")
def predict_risk(payload: PredictRiskRequest) -> dict[str, Any]:
    try:
        prob = predict_one(payload.model_dump(), version=ACTIVE_MODEL_VERSION)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "order_id": payload.order_id,
        "customer_id": payload.customer_id,
        "refund_risk_prob": float(prob),
        "risk_threshold": float(RISK_THRESHOLD),
        "high_refund_risk": bool(prob >= RISK_THRESHOLD),
    }


@app.post("/triage")
def triage(payload: TriageRequest) -> dict[str, Any]:
    try:
        category, confidence = classify_ticket(payload.text)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "category": category,
        "confidence": float(confidence),
    }


@app.post("/ask")
def ask(payload: AskRequest) -> dict[str, Any]:
    session = SESSIONS.setdefault(payload.session_id, Memory())
    result = run_agent(payload.message, session=session)
    return {
        "session_id": payload.session_id,
        "answer": result["answer"],
        "trace": result["trace"],
    }
