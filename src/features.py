"""Part A: Feature engineering for cleaned Swiggy Care orders."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED_FEATURES_PATH = Path("data/processed/orders_features.csv")

MEMBERSHIP_ORDER = {
    "Basic": 0,
    "Silver": 1,
    "Gold": 2,
}

DISTANCE_BINS = [-np.inf, 2.0, 5.0, 8.0, np.inf]
DISTANCE_LABELS = ["0-2km", "2-5km", "5-8km", "8km+"]

ONE_HOT_COLS = [
    "city_tier",
    "cuisine_category",
    "payment_mode",
    "weather",
]


def build_features(
    df: pd.DataFrame,
    output_path: str | Path | None = PROCESSED_FEATURES_PATH,
) -> pd.DataFrame:
    """Build Part A order features without scaling (scaling belongs in Part B)."""
    feat = df.copy()
    order_dt = pd.to_datetime(feat["order_date"], format="%d-%m-%Y", errors="coerce")

    feat["order_month"] = order_dt.dt.month.astype(int)
    feat["order_dayofweek"] = order_dt.dt.dayofweek.astype(int)
    feat["is_weekend"] = feat["order_dayofweek"].isin([5, 6]).astype(int)

    feat["delay_min"] = feat["actual_delivery_min"] - feat["promised_eta_min"]
    promised_safe = feat["promised_eta_min"].replace(0, np.nan)
    feat["delay_ratio"] = (feat["delay_min"] / promised_safe).fillna(0.0)

    items_safe = feat["items_count"].replace(0, np.nan)
    feat["value_per_item"] = (feat["order_value_inr"] / items_safe).fillna(0.0)

    feat["distance_band"] = pd.cut(
        feat["delivery_distance_km"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        include_lowest=True,
    ).astype(str)

    feat["membership_level_code"] = feat["membership_level"].map(MEMBERSHIP_ORDER).astype(int)

    # Preserve nominal source columns alongside one-hot columns for downstream joins/readability.
    dummies = pd.get_dummies(
        feat[ONE_HOT_COLS],
        prefix=ONE_HOT_COLS,
        dtype=int,
    )
    feat = pd.concat([feat, dummies], axis=1)

    # Guarantee required columns are present and retained.
    for col in ("customer_id", "order_id", "refund_requested"):
        if col not in feat.columns:
            raise KeyError(f"Missing required column: {col}")

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        feat.to_csv(out, index=False)

    return feat
