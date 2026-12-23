"""Part B Tasks 2-9: Train, evaluate, tune, audit fairness, and version models."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:  # pragma: no cover
    XGBClassifier = None
    HAS_XGBOOST = False

SEED = 42
FP_COST_INR = 15.0
FN_COST_INR = 120.0
DROP_COLS = {"order_id", "customer_id", "order_date", "refund_requested"}


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split model features into numeric and categorical (including one-hot segment)."""
    feature_cols = [c for c in df.columns if c not in DROP_COLS]
    cat_cols = [
        c
        for c in feature_cols
        if df[c].dtype == "object" or str(df[c].dtype) == "category" or c == "segment"
    ]
    num_cols = [c for c in feature_cols if c not in cat_cols]
    return num_cols, cat_cols


def build_preprocessor(num_cols: list[str], cat_cols: list[str], scale_numeric: bool = True) -> ColumnTransformer:
    """Fit-on-train-only preprocessor."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    cat_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", Pipeline(cat_steps), cat_cols),
        ],
        remainder="drop",
    )


def eval_binary_metrics(y_true: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = (proba >= threshold).astype(int)
    return {
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
    }


def compute_threshold_table(y_true: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    rows = []
    for thr in [0.2, 0.3, 0.4, 0.5]:
        pred = (proba >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        cost = fp * FP_COST_INR + fn * FN_COST_INR
        rows.append(
            {
                "threshold": thr,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "precision": float(precision_score(y_true, pred, zero_division=0)),
                "recall": float(recall_score(y_true, pred, zero_division=0)),
                "f1": float(f1_score(y_true, pred, zero_division=0)),
                "total_cost_inr": float(cost),
            }
        )
    return pd.DataFrame(rows)


def compute_fairness_table(df_test: pd.DataFrame, proba: np.ndarray, threshold: float) -> pd.DataFrame:
    pred = (proba >= threshold).astype(int)
    y_true = df_test["refund_requested"].to_numpy()
    rows = []
    for grp in ["Metro", "Tier-2"]:
        mask = (df_test["city_tier"] == grp).to_numpy()
        y_g = y_true[mask]
        p_g = pred[mask]
        rows.append(
            {
                "city_tier": grp,
                "n_test": int(mask.sum()),
                "n_pos": int(y_g.sum()),
                "predicted_risky_share": float(p_g.mean()),
                "recall": float(recall_score(y_g, p_g, zero_division=0)),
                "precision": float(precision_score(y_g, p_g, zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def run_training_pipeline(orders_model_path: str | Path = "data/processed/orders_model.csv") -> dict[str, Any]:
    df = pd.read_csv(orders_model_path)
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=SEED,
        stratify=df["refund_requested"],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    num_cols, cat_cols = get_feature_columns(df)
    y_train = train_df["refund_requested"].to_numpy()
    y_test = test_df["refund_requested"].to_numpy()

    # Baseline: always no refund
    zero_pred = np.zeros_like(y_test)
    majority_acc = float(accuracy_score(y_test, zero_pred))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # 1. Logistic Regression (L2, scaled)
    logreg_pipe = Pipeline(
        [
            ("prep", build_preprocessor(num_cols, cat_cols, scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)),
        ]
    )
    logreg_cv = cross_val_score(logreg_pipe, train_df, y_train, cv=cv, scoring="roc_auc")
    logreg_pipe.fit(train_df, y_train)
    logreg_train_auc = float(roc_auc_score(y_train, logreg_pipe.predict_proba(train_df)[:, 1]))
    logreg_proba = logreg_pipe.predict_proba(test_df)[:, 1]
    logreg_cm = confusion_matrix(y_test, (logreg_proba >= 0.5).astype(int), labels=[0, 1])

    # L1 vs L2 comparison (same preprocessor)
    prep_fit = build_preprocessor(num_cols, cat_cols, scale_numeric=True).fit(train_df, y_train)
    X_tr_enc = prep_fit.transform(train_df)
    feat_names = prep_fit.get_feature_names_out().tolist()

    lr_l2 = LogisticRegression(penalty="l2", C=1.0, solver="liblinear", max_iter=1000, random_state=SEED).fit(X_tr_enc, y_train)
    lr_l1 = LogisticRegression(penalty="l1", C=1.0, solver="liblinear", max_iter=1000, random_state=SEED).fit(X_tr_enc, y_train)
    l1_zero_cols = [feat_names[i] for i, coef in enumerate(lr_l1.coef_[0]) if coef == 0.0]

    # 2. Random Forest (OOB)
    rf_pipe = Pipeline(
        [
            ("prep", build_preprocessor(num_cols, cat_cols, scale_numeric=False)),
            ("clf", RandomForestClassifier(n_estimators=300, oob_score=True, n_jobs=-1, random_state=SEED)),
        ]
    )
    rf_cv = cross_val_score(rf_pipe, train_df, y_train, cv=cv, scoring="roc_auc")
    rf_pipe.fit(train_df, y_train)
    rf_train_auc = float(roc_auc_score(y_train, rf_pipe.predict_proba(train_df)[:, 1]))
    rf_proba = rf_pipe.predict_proba(test_df)[:, 1]

    # 3. XGBoost (or fallback guard)
    models_summary = [
        ("LogisticRegression", logreg_pipe, logreg_cv, logreg_train_auc, logreg_proba),
        ("RandomForest", rf_pipe, rf_cv, rf_train_auc, rf_proba),
    ]
    xgb_pipe = None
    if HAS_XGBOOST:
        pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
        xgb_pipe = Pipeline(
            [
                ("prep", build_preprocessor(num_cols, cat_cols, scale_numeric=False)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=300,
                        learning_rate=0.05,
                        max_depth=4,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        scale_pos_weight=pos_weight,
                        eval_metric="logloss",
                        random_state=SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        xgb_cv = cross_val_score(xgb_pipe, train_df, y_train, cv=cv, scoring="roc_auc")
        xgb_pipe.fit(train_df, y_train)
        xgb_train_auc = float(roc_auc_score(y_train, xgb_pipe.predict_proba(train_df)[:, 1]))
        xgb_proba = xgb_pipe.predict_proba(test_df)[:, 1]
        models_summary.append(("XGBoost", xgb_pipe, xgb_cv, xgb_train_auc, xgb_proba))

    # Tuning (average_precision fits imbalanced refund risk)
    scoring_metric = "average_precision"
    rf_grid = GridSearchCV(
        Pipeline(
            [
                ("prep", build_preprocessor(num_cols, cat_cols, scale_numeric=False)),
                ("clf", RandomForestClassifier(oob_score=False, random_state=SEED, n_jobs=-1)),
            ]
        ),
        param_grid={
            "clf__n_estimators": [150, 300, 500],
            "clf__max_depth": [5, 10, None],
            "clf__min_samples_leaf": [1, 3, 5],
        },
        cv=cv,
        scoring=scoring_metric,
        n_jobs=-1,
    )
    rf_grid.fit(train_df, y_train)
    n_grid_combos = int(np.prod([len(v) for v in rf_grid.param_grid.values()]))

    tuned_candidates: list[tuple[str, Any, float]] = [
        ("RandomForest_Tuned", rf_grid.best_estimator_, float(rf_grid.best_score_))
    ]

    xgb_rand = None
    n_rand_iter = 20
    if HAS_XGBOOST:
        xgb_rand = RandomizedSearchCV(
            Pipeline(
                [
                    ("prep", build_preprocessor(num_cols, cat_cols, scale_numeric=False)),
                    ("clf", XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1)),
                ]
            ),
            param_distributions={
                "clf__n_estimators": [150, 300, 500],
                "clf__max_depth": [3, 4, 6, 8],
                "clf__learning_rate": [0.02, 0.05, 0.1],
                "clf__subsample": [0.7, 0.85, 1.0],
                "clf__colsample_bytree": [0.7, 0.85, 1.0],
            },
            n_iter=n_rand_iter,
            cv=cv,
            scoring=scoring_metric,
            random_state=SEED,
            n_jobs=-1,
        )
        xgb_rand.fit(train_df, y_train)
        tuned_candidates.append(("XGBoost_Tuned", xgb_rand.best_estimator_, float(xgb_rand.best_score_)))

    # Champion chosen strictly by CV score (not test score)
    champ_name, champ_model, champ_cv_score = max(tuned_candidates, key=lambda x: x[2])
    champ_proba = champ_model.predict_proba(test_df)[:, 1]
    thresh_df = compute_threshold_table(y_test, champ_proba)
    best_thr_row = thresh_df.sort_values("total_cost_inr", ascending=True).iloc[0]
    risk_threshold = float(best_thr_row["threshold"])

    # Best untuned baseline by CV ROC AUC -> model_v1.pkl
    best_base_name, best_base_model, _, _, _ = max(models_summary, key=lambda x: float(np.mean(x[2])))

    Path("models").mkdir(parents=True, exist_ok=True)
    joblib.dump(best_base_model, "models/model_v1.pkl")
    joblib.dump(champ_model, "models/model_v2.pkl")

    # RF feature importances (impurity + permutation on ROC AUC)
    rf_clf = rf_pipe.named_steps["clf"]
    rf_feat_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    imp_series = pd.Series(rf_clf.feature_importances_, index=rf_feat_names).sort_values(ascending=False)
    top10_cols = imp_series.head(10).index.tolist()

    perm = permutation_importance(
        rf_pipe,
        test_df,
        y_test,
        n_repeats=10,
        scoring="roc_auc",
        random_state=SEED,
        n_jobs=-1,
    )
    # Map feature importances cleanly for reporting
    imp_df = pd.DataFrame(
        {
            "feature": top10_cols,
            "impurity_importance": [float(imp_series[c]) for c in top10_cols],
        }
    )

    fairness_df = compute_fairness_table(test_df, champ_proba, risk_threshold)

    registry_text = "\n".join(
        [
            "| Version | File | Training Data | Model | Key Hyperparams | Test ROC AUC | Test F1 | Date |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
            f"| v1 | models/model_v1.pkl | data/processed/orders_model.csv (80/20 stratified) | {best_base_name} | untuned baseline | "
            f"{eval_binary_metrics(y_test, best_base_model.predict_proba(test_df)[:, 1])['roc_auc']:.4f} | "
            f"{eval_binary_metrics(y_test, best_base_model.predict_proba(test_df)[:, 1])['f1']:.4f} | {date.today().isoformat()} |",
            f"| v2 | models/model_v2.pkl | data/processed/orders_model.csv (80/20 stratified) | {champ_name} | tuned via {scoring_metric} (thr={risk_threshold}) | "
            f"{eval_binary_metrics(y_test, champ_proba)['roc_auc']:.4f} | "
            f"{eval_binary_metrics(y_test, champ_proba, risk_threshold)['f1']:.4f} | {date.today().isoformat()} |",
        ]
    )
    Path("models/model_registry.md").write_text(
        "# Model Registry\n\n" + registry_text + "\n",
        encoding="utf-8",
    )

    return {
        "train_counts": train_df["refund_requested"].value_counts().to_dict(),
        "test_counts": test_df["refund_requested"].value_counts().to_dict(),
        "majority_accuracy": majority_acc,
        "logreg_cm": logreg_cm,
        "models_summary": models_summary,
        "l1_zeros": int((lr_l1.coef_[0] == 0.0).sum()),
        "l2_zeros": int((lr_l2.coef_[0] == 0.0).sum()),
        "l1_removed_features": l1_zero_cols,
        "rf_oob_score": float(rf_clf.oob_score_),
        "top10_impurity": imp_df,
        "perm_importances_mean": perm.importances_mean.tolist(),
        "n_grid_combos": n_grid_combos,
        "n_rand_iter": n_rand_iter,
        "rf_grid_best_params": rf_grid.best_params_,
        "rf_grid_best_score": float(rf_grid.best_score_),
        "xgb_rand_best_params": xgb_rand.best_params_ if xgb_rand else None,
        "xgb_rand_best_score": float(xgb_rand.best_score_) if xgb_rand else None,
        "champion_name": champ_name,
        "champion_cv_score": champ_cv_score,
        "risk_threshold": risk_threshold,
        "thresholds": thresh_df,
        "fairness": fairness_df,
    }
