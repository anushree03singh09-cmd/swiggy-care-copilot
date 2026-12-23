"""Part A: Leak-free feature engineering and preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "order_hour",
    "order_dayofweek",
    "items_count",
    "order_value_inr",
    "log_order_value_inr",
    "delivery_distance_km",
    "promised_eta_min",
    "actual_delivery_min",
    "delay_min",
    "delay_pos_min",
    "eta_ratio",
    "restaurant_rating",
    "rating_missing",
    "customer_age",
    "age_missing",
    "customer_tenure_days",
    "tenure_capped_400",
    "orders_last_90d",
    "avg_order_value_inr",
    "value_vs_aov_ratio",
    "is_peak_dinner",
    "is_high_item_count",
    "is_late_30m",
    "is_late_60m",
    "is_wallet_payment",
    "is_high_value_outlier",
]

CATEGORICAL_FEATURES = [
    "city",
    "city_tier",
    "cuisine_category",
    "membership_level",
    "payment_mode",
    "weather",
]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain features from order and customer columns (no target leakage)."""
    out = df.copy()

    delay_min = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_min"] = delay_min
    out["delay_pos_min"] = np.clip(delay_min, 0, None)
    out["eta_ratio"] = out["actual_delivery_min"] / out["promised_eta_min"].replace(0, np.nan)

    out["log_order_value_inr"] = np.log1p(np.clip(out["order_value_inr"], 0, None))
    out["value_vs_aov_ratio"] = out["order_value_inr"] / out["avg_order_value_inr"].replace(0, np.nan)

    out["rating_missing"] = out["restaurant_rating"].isna().astype(int)
    out["age_missing"] = out["customer_age"].isna().astype(int)
    out["tenure_capped_400"] = np.minimum(out["customer_tenure_days"], 400)

    out["is_peak_dinner"] = out["order_hour"].between(19, 22).astype(int)
    out["is_high_item_count"] = (out["items_count"] >= 5).astype(int)
    out["is_late_30m"] = (out["delay_pos_min"] >= 30).astype(int)
    out["is_late_60m"] = (out["delay_pos_min"] >= 60).astype(int)
    out["is_wallet_payment"] = (out["payment_mode"] == "Wallet").astype(int)
    out["is_high_value_outlier"] = (out["order_value_inr"] >= 4500).astype(int)

    return out


def build_preprocessor() -> ColumnTransformer:
    """Build fit-on-train-only preprocessing pipeline for tabular refund-risk models."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
