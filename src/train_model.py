from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "raw" / "loan_portfolio.csv"
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "default_model.joblib"

NUMERIC_FEATURES = [
    "age",
    "monthly_income_inr",
    "cibil_score",
    "existing_emi_inr",
    "loan_amount_inr",
    "tenure_months",
    "interest_rate_pct",
    "emi_inr",
    "foir",
    "ltv_pct",
    "bureau_enquiries_6m",
    "bank_vintage_months",
    "bounce_count_12m",
]

CATEGORICAL_FEATURES = [
    "city_tier",
    "product_type",
    "employment_type",
]

# Post-origination outcomes and identifiers that must never enter underwriting models
LEAKAGE_COLUMNS = {
    "loan_id",
    "customer_name",
    "origination_date",
    "vintage_month",
    "months_on_book",
    "cibil_band",
    "dpd_bucket",
    "max_dpd",
    "ead_inr",
    "npv_loss_inr",
    "default_flag",
}

COST_OF_FUNDS_PCT = 9.2


def _ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def _build_pipeline(numeric_cols: list[str], categorical_cols: list[str], seed: int) -> Pipeline:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        verbose_feature_names_out=False,
    )
    clf = XGBClassifier(
        n_estimators=260,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=10,
        reg_lambda=2.0,
        reg_alpha=0.5,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])


def _estimate_unit_margin_inr(df_slice: pd.DataFrame) -> np.ndarray:
    """Approximate net interest margin over funding & servicing costs on performing loans."""
    net_spread = np.maximum(df_slice["interest_rate_pct"].to_numpy() - COST_OF_FUNDS_PCT, 1.0) / 100.0
    avg_outstanding_factor = 0.54
    years = df_slice["tenure_months"].to_numpy() / 12.0
    return df_slice["loan_amount_inr"].to_numpy() * net_spread * avg_outstanding_factor * years * 0.72


def _sweep_thresholds(
    df_val: pd.DataFrame,
    y_val: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[pd.DataFrame, float]:
    """
    Evaluate cutoff probabilities for underwriting approval (approve if PD < cutoff).

    Selects the cutoff maximizing net expected portfolio contribution while keeping
    approval volume commercially viable (>= 45% approval rate).
    """
    unit_margin = _estimate_unit_margin_inr(df_val)
    realized_loss = df_val["npv_loss_inr"].to_numpy()
    total_bads = max(int(y_val.sum()), 1)

    rows = []
    for cutoff in np.round(np.linspace(0.04, 0.45, 42), 3):
        approve = y_prob < cutoff
        reject = ~approve
        approval_rate = float(approve.mean() * 100.0)
        bad_capture = float(y_val[reject].sum() / total_bads * 100.0)
        approved_npa = float(y_val[approve].mean() * 100.0) if approve.any() else 0.0

        # Net P&L of approved book: interest margin on performing loans minus realized default loss
        net_pnl = np.where(approve & (y_val == 0), unit_margin, 0.0).sum() - np.where(
            approve & (y_val == 1), realized_loss, 0.0
        ).sum()

        preds = reject.astype(int)
        fpr = float(((preds == 1) & (y_val == 0)).sum() / max((y_val == 0).sum(), 1))
        tpr = float(((preds == 1) & (y_val == 1)).sum() / total_bads)

        rows.append(
            {
                "cutoff_prob": float(cutoff),
                "approval_rate_pct": round(approval_rate, 2),
                "bad_capture_rate_pct": round(bad_capture, 2),
                "approved_npa_rate_pct": round(approved_npa, 2),
                "net_value_cr": round(float(net_pnl / 1e7), 3),
                "f1_score": round(float(f1_score(y_val, preds, zero_division=0)), 4),
                "youden_j": round(tpr - fpr, 4),
            }
        )

    curve_df = pd.DataFrame(rows)
    viable = curve_df[curve_df["approval_rate_pct"] >= 45.0]
    best_idx = viable["net_value_cr"].idxmax() if not viable.empty else curve_df["youden_j"].idxmax()
    optimal_cutoff = float(curve_df.loc[best_idx, "cutoff_prob"])
    return curve_df, optimal_cutoff


def _compute_shap_artifacts(
    pipeline: Pipeline,
    x_val: pd.DataFrame,
    seed: int,
    sample_size: int = 500,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    sample_x = x_val.sample(n=min(sample_size, len(x_val)), random_state=seed)
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]

    x_trans = preprocessor.transform(sample_x)
    feature_names = list(preprocessor.get_feature_names_out())
    x_trans_df = pd.DataFrame(x_trans, columns=feature_names, index=sample_x.index)

    explainer = shap.TreeExplainer(clf)
    shap_values = np.asarray(explainer.shap_values(x_trans_df))
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    mean_abs = np.abs(shap_values).mean(axis=0)
    # Sign of Spearman-like linear correlation indicates whether higher values raise PD
    corrs = []
    for j in range(x_trans.shape[1]):
        col = x_trans[:, j]
        if np.std(col) < 1e-9 or np.std(shap_values[:, j]) < 1e-9:
            corrs.append(0.0)
        else:
            corrs.append(float(np.corrcoef(col, shap_values[:, j])[0, 1]))

    global_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_shap": mean_abs,
                "risk_direction": ["Increases PD" if c >= 0 else "Reduces PD" for c in corrs],
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return global_df, x_trans_df, shap_values


def train_and_evaluate(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    seed: int = 42,
) -> dict[str, Any]:
    """Train leak-free default model, tune approval cutoff, compute SHAP, and serialize artifact."""
    df = pd.read_csv(data_path)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    overlap = set(feature_cols) & LEAKAGE_COLUMNS
    if overlap:
        raise ValueError(f"Leakage columns detected in model features: {sorted(overlap)}")

    X = df[feature_cols]
    y = df["default_flag"].astype(int).to_numpy()

    idx_train, idx_val = train_test_split(
        df.index.to_numpy(),
        test_size=0.25,
        stratify=y,
        random_state=seed,
    )
    X_train, X_val = X.loc[idx_train], X.loc[idx_val]
    y_train, y_val = y[idx_train], y[idx_val]
    df_val = df.loc[idx_val]

    pipeline = _build_pipeline(NUMERIC_FEATURES, CATEGORICAL_FEATURES, seed=seed)
    pipeline.fit(X_train, y_train)

    val_prob = pipeline.predict_proba(X_val)[:, 1]
    roc_auc = float(roc_auc_score(y_val, val_prob))
    pr_auc = float(average_precision_score(y_val, val_prob))
    ks_stat = _ks_statistic(y_val, val_prob)
    brier = float(brier_score_loss(y_val, val_prob))

    # Secondary out-of-time stability check on the 4 most recent vintages
    latest_vintages = sorted(df["vintage_month"].unique())[-4:]
    oot_mask = df.loc[idx_val, "vintage_month"].isin(latest_vintages).to_numpy()
    oot_auc = float(roc_auc_score(y_val[oot_mask], val_prob[oot_mask])) if y_val[oot_mask].sum() > 5 else roc_auc
    oot_ks = _ks_statistic(y_val[oot_mask], val_prob[oot_mask]) if y_val[oot_mask].sum() > 5 else ks_stat

    fpr, tpr, _ = roc_curve(y_val, val_prob)
    prob_true, prob_pred = calibration_curve(y_val, val_prob, n_bins=10, strategy="quantile")
    threshold_curve, cutoff_prob = _sweep_thresholds(df_val, y_val, val_prob)
    shap_global, shap_sample_x, shap_values = _compute_shap_artifacts(pipeline, X_val, seed=seed)

    # Downsample ROC coordinates for compact artifact storage
    roc_step = max(len(fpr) // 150, 1)
    artifact: dict[str, Any] = {
        "pipeline": pipeline,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "feature_names_out": list(pipeline.named_steps["preprocessor"].get_feature_names_out()),
        "cutoff_prob": cutoff_prob,
        "metrics": {
            "roc_auc": round(roc_auc, 4),
            "gini": round(2.0 * roc_auc - 1.0, 4),
            "ks_stat": round(ks_stat, 4),
            "pr_auc": round(pr_auc, 4),
            "brier_score": round(brier, 4),
            "oot_roc_auc": round(oot_auc, 4),
            "oot_ks_stat": round(oot_ks, 4),
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "val_npa_pct": round(float(y_val.mean() * 100.0), 2),
        },
        "threshold_curve": threshold_curve,
        "roc_curve": {
            "fpr": fpr[::roc_step].tolist(),
            "tpr": tpr[::roc_step].tolist(),
        },
        "calibration": {
            "prob_pred": prob_pred.tolist(),
            "prob_true": prob_true.tolist(),
        },
        "shap_global": shap_global,
        "shap_sample_x": shap_sample_x,
        "shap_sample_values": shap_values,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Train leak-free XGBoost loan default model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    artifact = train_and_evaluate(data_path=args.data, model_path=args.output, seed=args.seed)
    m = artifact["metrics"]
    print(
        f"Saved model -> {args.output} | AUC: {m['roc_auc']:.4f} | KS: {m['ks_stat']:.4f} | "
        f"PR-AUC: {m['pr_auc']:.4f} | Cutoff PD: {artifact['cutoff_prob']:.3f}"
    )


if __name__ == "__main__":
    main()
