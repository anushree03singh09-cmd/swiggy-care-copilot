"""Part A: Raw data loading, auditing, cleaning, and deterministic splits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
SEED = 2604


def load_raw_data(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Load raw orders, tickets, and policy text without mutating disk files."""
    orders = pd.read_csv(raw_dir / "orders.csv")
    tickets = pd.read_csv(raw_dir / "tickets.csv")
    policies = (raw_dir / "policies.md").read_text(encoding="utf-8")
    return orders, tickets, policies


def audit_orders(orders: pd.DataFrame) -> dict[str, Any]:
    """Compute data-quality metrics for docs/data_audit.md."""
    exact_dups = int(orders.duplicated().sum())
    dup_order_ids = int(orders["order_id"].duplicated().sum())
    missing_counts = {k: int(v) for k, v in orders.isna().sum().items() if v > 0}

    q1 = orders["order_value_inr"].quantile(0.25)
    q3 = orders["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    value_outliers = int((orders["order_value_inr"] > upper_fence).sum())

    parsed_dates = pd.to_datetime(orders["order_date"], format="%d-%m-%Y", errors="coerce")
    invalid_dates = int(parsed_dates.isna().sum())

    delay = orders["actual_delivery_min"] - orders["promised_eta_min"]
    return {
        "rows_raw": int(len(orders)),
        "columns": int(orders.shape[1]),
        "unique_order_ids": int(orders["order_id"].nunique()),
        "exact_duplicate_rows": exact_dups,
        "duplicate_order_id_rows": dup_order_ids,
        "invalid_dates_dd_mm_yyyy": invalid_dates,
        "date_min": str(parsed_dates.min().date()),
        "date_max": str(parsed_dates.max().date()),
        "missing_counts": missing_counts,
        "order_value_iqr_upper_fence": float(upper_fence),
        "order_value_outliers_gt_fence": value_outliers,
        "negative_delay_rows": int((delay < 0).sum()),
        "refund_rate": float(orders["refund_requested"].mean()),
    }


def clean_orders(orders: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate exact rows and normalize types; keep outliers for feature flagging."""
    df = orders.drop_duplicates().copy()
    df["order_date_parsed"] = pd.to_datetime(df["order_date"], format="%d-%m-%Y")
    df["order_day_of_year"] = df["order_date_parsed"].dt.dayofyear
    df["order_dayofweek"] = df["order_date_parsed"].dt.dayofweek
    return df.reset_index(drop=True)


def make_splits(
    df: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train / validation / test split on refund_requested."""
    train_val, test = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df["refund_requested"],
    )
    rel_val = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=rel_val,
        random_state=seed,
        stratify=train_val["refund_requested"],
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def prepare_and_save(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run audit, cleaning, splitting, and persist artifacts to data/processed/."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    orders, tickets, policies = load_raw_data(raw_dir)
    audit = audit_orders(orders)

    clean_ord = clean_orders(orders)
    train, val, test = make_splits(clean_ord, seed=seed)

    clean_ord.to_parquet(processed_dir / "orders_clean.parquet", index=False)
    train.to_parquet(processed_dir / "orders_train.parquet", index=False)
    val.to_parquet(processed_dir / "orders_val.parquet", index=False)
    test.to_parquet(processed_dir / "orders_test.parquet", index=False)
    tickets.to_csv(processed_dir / "tickets_clean.csv", index=False)

    summary = {
        "audit": audit,
        "policy_chars": len(policies),
        "splits": {
            "train": int(len(train)),
            "val": int(len(val)),
            "test": int(len(test)),
        },
    }
    (processed_dir / "data_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = prepare_and_save()
    print(json.dumps(result, indent=2))
