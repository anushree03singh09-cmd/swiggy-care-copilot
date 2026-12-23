"""Part A: Raw order/ticket readers, auditing, and cleaning."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROCESSED_ORDERS_PATH = Path("data/processed/orders_clean.csv")


def read_orders(path: str | Path) -> pd.DataFrame:
    """Read orders CSV into a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path: str | Path) -> pd.DataFrame:
    """Read tickets CSV into a DataFrame."""
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> dict[str, Any]:
    """Return shape, dtypes, missing counts, duplicate count, and numeric summary."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    describe_df = df[numeric_cols].describe() if numeric_cols else pd.DataFrame()
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": describe_df,
    }


def clean_orders(
    df: pd.DataFrame,
    output_path: str | Path | None = PROCESSED_ORDERS_PATH,
) -> pd.DataFrame:
    """Deduplicate raw orders, parse dates, impute missing fields, and flag IQR outliers."""
    cleaned = df.drop_duplicates(keep="first").copy()

    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%d-%m-%Y")

    # Median resists right-skew and injected extreme order values in INR.
    rating_median = float(cleaned["restaurant_rating"].median())
    age_median = float(cleaned["customer_age"].median())
    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(rating_median)
    cleaned["customer_age"] = cleaned["customer_age"].fillna(age_median)

    # Flag IQR outliers on order_value_inr instead of deleting them.
    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    cleaned["is_high_value_order"] = cleaned["order_value_inr"] > upper_fence

    cleaned = cleaned.drop_duplicates(subset=["order_id"], keep="first").reset_index(drop=True)

    # Safety fallback in case any future column introduces nulls.
    if cleaned.isna().any().any():
        for col in cleaned.columns:
            if cleaned[col].isna().any():
                if pd.api.types.is_numeric_dtype(cleaned[col]):
                    cleaned[col] = cleaned[col].fillna(cleaned[col].median())
                else:
                    cleaned[col] = cleaned[col].fillna(cleaned[col].mode().iloc[0])

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(out, index=False)

    return cleaned
