"""Part B Task 1: Customer segmentation with K-Means and segment profiling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEGMENT_FEATURES = [
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days",
]

SEGMENTER_PATH = Path("models/segmenter.pkl")
CUSTOMER_SEGMENTS_PATH = Path("data/processed/customer_segments.csv")
ORDERS_MODEL_PATH = Path("data/processed/orders_model.csv")


def build_customer_table(orders_df: pd.DataFrame) -> pd.DataFrame:
    """One row per customer_id holding the three segmentation columns."""
    return (
        orders_df.groupby("customer_id", as_index=False)[SEGMENT_FEATURES]
        .first()
        .sort_values("customer_id")
        .reset_index(drop=True)
    )


def evaluate_k_range(
    customer_df: pd.DataFrame,
    k_values: range | list[int] = range(2, 7),
    random_state: int = 42,
) -> tuple[pd.DataFrame, StandardScaler, np.ndarray]:
    """Standardise features and compute inertia and silhouette score for K in 2..6."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(customer_df[SEGMENT_FEATURES])

    rows: list[dict[str, Any]] = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        rows.append(
            {
                "k": int(k),
                "inertia": float(km.inertia_),
                "silhouette": sil,
            }
        )
    return pd.DataFrame(rows), scaler, X_scaled


def choose_k(metrics_df: pd.DataFrame) -> int:
    """Pick K balancing silhouette score and elbow curvature (defaulting to highest silhouette)."""
    # Prefer K in [3, 4, 5] if within 0.02 of peak silhouette, else argmax silhouette.
    best_sil = metrics_df["silhouette"].max()
    candidates = metrics_df[metrics_df["silhouette"] >= best_sil - 0.02]
    if not candidates.empty:
        return int(candidates.sort_values(["k", "silhouette"], ascending=[True, False]).iloc[0]["k"])
    return int(metrics_df.sort_values("silhouette", ascending=False).iloc[0]["k"])


def name_segments(customer_df: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    """Assign short business names based on cluster centroids."""
    tmp = customer_df.copy()
    tmp["_cluster"] = labels
    means = tmp.groupby("_cluster")[SEGMENT_FEATURES].mean()

    order_rank = means["orders_last_90d"].rank()
    aov_rank = means["avg_order_value_inr"].rank()
    tenure_rank = means["customer_tenure_days"].rank()

    names: dict[int, str] = {}
    used: set[str] = set()
    for cid in means.index:
        if aov_rank.loc[cid] == means.shape[0] and tenure_rank.loc[cid] >= means.shape[0] - 1:
            candidate = "High-Value Veterans"
        elif order_rank.loc[cid] == means.shape[0]:
            candidate = "Frequent Loyalist"
        elif tenure_rank.loc[cid] == 1.0 and order_rank.loc[cid] <= 2.0:
            candidate = "Newcomers"
        elif aov_rank.loc[cid] >= means.shape[0] - 1:
            candidate = "Big-Basket Occasional"
        else:
            candidate = "Everyday Core"

        if candidate in used:
            candidate = f"{candidate} ({int(cid)})"
        used.add(candidate)
        names[int(cid)] = candidate
    return names


def fit_and_save_segments(
    orders_features_df: pd.DataFrame,
    chosen_k: int | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit final segmenter, attach segment to orders, save CSVs and models/segmenter.pkl."""
    cust_df = build_customer_table(orders_features_df)
    metrics_df, scaler, X_scaled = evaluate_k_range(cust_df, range(2, 7), random_state=random_state)
    k = chosen_k if chosen_k is not None else choose_k(metrics_df)

    kmeans = KMeans(n_clusters=k, n_init=20, random_state=random_state)
    cluster_ids = kmeans.fit_predict(X_scaled)
    label_map = name_segments(cust_df, cluster_ids)

    cust_segments = pd.DataFrame(
        {
            "customer_id": cust_df["customer_id"],
            "cluster_id": cluster_ids,
            "segment": [label_map[int(c)] for c in cluster_ids],
        }
    )

    orders_model = orders_features_df.merge(
        cust_segments[["customer_id", "segment"]],
        on="customer_id",
        how="left",
    )

    profile_cust = (
        cust_df.assign(segment=cust_segments["segment"])
        .groupby("segment", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            mean_orders_90d=("orders_last_90d", "mean"),
            mean_aov_inr=("avg_order_value_inr", "mean"),
            mean_tenure_days=("customer_tenure_days", "mean"),
        )
    )
    profile_refund = (
        orders_model.groupby("segment", as_index=False)["refund_requested"]
        .mean()
        .rename(columns={"refund_requested": "refund_rate"})
    )
    profile_df = profile_cust.merge(profile_refund, on="segment", how="left")
    profile_df["refund_rate_pct"] = profile_df["refund_rate"] * 100.0

    CUSTOMER_SEGMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SEGMENTER_PATH.parent.mkdir(parents=True, exist_ok=True)

    cust_segments.to_csv(CUSTOMER_SEGMENTS_PATH, index=False)
    orders_model.to_csv(ORDERS_MODEL_PATH, index=False)
    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": kmeans,
            "features": SEGMENT_FEATURES,
            "label_map": label_map,
            "k": k,
        },
        SEGMENTER_PATH,
    )

    return {
        "k": k,
        "metrics": metrics_df,
        "profile": profile_df,
        "customer_segments": cust_segments,
        "orders_model": orders_model,
    }
