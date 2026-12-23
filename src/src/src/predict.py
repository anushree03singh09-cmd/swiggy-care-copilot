"""Parts B & F: Model loading, single-order risk scoring, and batch CSV scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.features import build_features

# Update to match the cheapest threshold in docs/modelling_report.md after running train.py.
RISK_THRESHOLD: float = 0.3

MODEL_PATHS = {
    "v1": Path("models/model_v1.pkl"),
    "v2": Path("models/model_v2.pkl"),
}
CUSTOMER_SEGMENTS_PATH = Path("data/processed/customer_segments.csv")


def load_model(version: str = "v2") -> Any:
    """Load a versioned model artifact ('v1' or 'v2')."""
    key = version.lower().strip()
    if key not in MODEL_PATHS:
        raise ValueError(f"Unknown model version '{version}'. Expected one of {list(MODEL_PATHS)}.")
    path = MODEL_PATHS[key]
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at {path}. Run src/train.py first.")
    return joblib.load(path)


def _attach_segment(df: pd.DataFrame, segments_path: Path = CUSTOMER_SEGMENTS_PATH) -> pd.DataFrame:
    out = df.copy()
    if segments_path.exists():
        seg_df = pd.read_csv(segments_path)[["customer_id", "segment"]].drop_duplicates("customer_id")
        out = out.merge(seg_df, on="customer_id", how="left")
    out["segment"] = out.get("segment", pd.Series(["Everyday Core"] * len(out))).fillna("Everyday Core")
    return out


def predict_one(order_dict: dict[str, Any], version: str = "v2") -> float:
    """Return refund-risk probability for one cleaned order dict (excluding refund_requested)."""
    row_df = pd.DataFrame([order_dict])
    feat_df = build_features(row_df, output_path=None)
    feat_df = _attach_segment(feat_df)
    model = load_model(version)
    proba = float(model.predict_proba(feat_df)[:, 1][0])
    return proba


def predict_batch(
    input_csv: str | Path,
    output_csv: str | Path,
    version: str = "v2",
) -> pd.DataFrame:
    """Score orders from input_csv and write predictions to output_csv."""
    raw_df = pd.read_csv(input_csv)
    feat_df = build_features(raw_df, output_path=None)
    feat_df = _attach_segment(feat_df)
    model = load_model(version)
    probs = model.predict_proba(feat_df)[:, 1]

    result = raw_df.copy()
    result["refund_risk_prob"] = probs
    result["high_refund_risk"] = (result["refund_risk_prob"] >= RISK_THRESHOLD).astype(int)

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)
    return result
