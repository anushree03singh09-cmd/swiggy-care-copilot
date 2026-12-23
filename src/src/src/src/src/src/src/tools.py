"""Part E Task 1: Plain Python tools for order lookup, compensation, risk, and policy RAG."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.features import build_features
from src.predict import RISK_THRESHOLD, _attach_segment, load_model
from src.rag import load_section_store, retrieve

ORDERS_CLEAN_PATH = Path("data/processed/orders_clean.csv")
ORDER_ID_RE = re.compile(r"^ORD\d{6}$")


def _validate_order_id(order_id: str) -> str | None:
    if not isinstance(order_id, str) or not ORDER_ID_RE.match(order_id.strip()):
        return f"Malformed order_id '{order_id}'. Expected ORD followed by exactly 6 digits."
    return None


def get_order_details(order_id: str, orders_path: Path = ORDERS_CLEAN_PATH) -> dict[str, Any]:
    """Look up an order in orders_clean.csv and return key operational details or an error."""
    err = _validate_order_id(order_id)
    if err:
        return {"error": err, "order_id": order_id}

    if not orders_path.exists():
        return {"error": f"Orders file not found at {orders_path}."}

    df = pd.read_csv(orders_path)
    matches = df[df["order_id"] == order_id.strip()]
    if matches.empty:
        return {"error": f"Order {order_id.strip()} not found.", "order_id": order_id.strip()}

    row = matches.iloc[0]
    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])
    delay_min = actual - promised

    return {
        "order_id": str(row["order_id"]),
        "customer_id": str(row["customer_id"]),
        "city": str(row["city"]),
        "city_tier": str(row["city_tier"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": delay_min,
        "order_value_inr": float(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str, orders_path: Path = ORDERS_CLEAN_PATH) -> dict[str, Any]:
    """Apply policy P01 exactly: >=60m -> INR 100, >=30m -> INR 50, else INR 0."""
    details = get_order_details(order_id, orders_path=orders_path)
    if "error" in details:
        return details

    delay = int(details["delay_min"])
    if delay >= 60:
        amount = 100
    elif delay >= 30:
        amount = 50
    else:
        amount = 0

    return {
        "order_id": details["order_id"],
        "delay_min": delay,
        "compensation_inr": amount,
        "policy_id": "P01",
    }


def predict_refund_risk(
    order_id: str,
    orders_path: Path = ORDERS_CLEAN_PATH,
    version: str = "v2",
) -> dict[str, Any]:
    """Build Part A features, score with models/model_v2.pkl, and compare to RISK_THRESHOLD."""
    err = _validate_order_id(order_id)
    if err:
        return {"error": err, "order_id": order_id}

    if not orders_path.exists():
        return {"error": f"Orders file not found at {orders_path}."}

    df = pd.read_csv(orders_path)
    matches = df[df["order_id"] == order_id.strip()]
    if matches.empty:
        return {"error": f"Order {order_id.strip()} not found.", "order_id": order_id.strip()}

    row_df = matches.drop(columns=["refund_requested"], errors="ignore").copy()
    feat_df = build_features(row_df, output_path=None)
    feat_df = _attach_segment(feat_df)
    model = load_model(version)
    prob = float(model.predict_proba(feat_df)[:, 1][0])

    return {
        "order_id": order_id.strip(),
        "refund_risk_prob": prob,
        "threshold": float(RISK_THRESHOLD),
        "high_refund_risk": bool(prob >= RISK_THRESHOLD),
    }


def search_policy(query: str, k: int = 3) -> dict[str, Any]:
    """Retrieve top-k policy chunks using Part D's section store."""
    store = load_section_store()
    hits = retrieve(query=query, k=k, store=store)
    return {
        "query": query,
        "results": hits,
    }
