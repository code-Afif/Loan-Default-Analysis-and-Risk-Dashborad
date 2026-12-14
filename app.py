from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.eda_metrics import (
    CIBIL_BAND_ORDER,
    DPD_BUCKET_ORDER,
    build_foir_cibil_matrix,
    build_segment_summary,
    build_vintage_cohorts,
    compute_iv_ranking,
    compute_portfolio_kpis,
)
from src.train_model import CATEGORICAL_FEATURES, NUMERIC_FEATURES

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "raw" / "loan_portfolio.csv"
MODEL_PATH = ROOT_DIR / "models" / "default_model.joblib"

RISK_COLORS = {
    "navy": "#1E3A5F",
    "slate": "#475569",
    "crimson": "#DC2626",
    "amber": "#D97706",
    "emerald": "#059669",
    "teal": "#0D9488",
}

st.set_page_config(
    page_title="Credit Risk & Default Analytics",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 6px;
            padding: 0.75rem 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_portfolio(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["cibil_band"] = pd.Categorical(df["cibil_band"], categories=CIBIL_BAND_ORDER, ordered=True)
    df["dpd_bucket"] = pd.Categorical(df["dpd_bucket"], categories=DPD_BUCKET_ORDER, ordered=True)
    return df


@st.cache_resource(show_spinner=False)
def load_model_artifact(path: Path) -> dict:
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def cached_iv_analysis(df_subset: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    candidate_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    return compute_iv_ranking(df_subset, candidate_features, target_col="default_flag", bins=8)


def render_overview_tab(df: pd.DataFrame) -> None:
    kpis = compute_portfolio_kpis(df)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Active Accounts", f"{kpis.total_loans:,}", f"Disbursed: INR {kpis.disbursed_cr:.1f} Cr")
    c2.metric("Exposure at Default (EAD)", f"INR {kpis.total_ead_cr:.2f} Cr", f"Weighted Yield: {kpis.weighted_yield_pct:.2f}%")
    c3.metric("90+ DPD NPA Rate", f"{kpis.npa_rate_pct:.2f}%", f"EAD NPA: {kpis.ead_npa_rate_pct:.2f}%")
    c4.metric("Realized NPV Loss", f"INR {kpis.npv_loss_cr:.2f} Cr", f"Loss / EAD: {kpis.loss_rate_pct:.2f}%")
    c5.metric("Avg FOIR / Med CIBIL", f"{kpis.avg_foir_pct:.1f}% / {kpis.median_cibil:.0f}", f"SMA-2 Share: {kpis.sma2_share_pct:.2f}%")

    col_left, col_right = st.columns(2)

    with col_left:
        dpd_summary = build_segment_summary(df, "dpd_bucket")
        fig_dpd = make_subplots(specs=[[{"secondary_y": True}]])
        fig_dpd.add_trace(
            go.Bar(
                x=dpd_summary["dpd_bucket"].astype(str),
                y=dpd_summary["ead_cr"],
                name="EAD (INR Cr)",
                marker_color=RISK_COLORS["navy"],
                text=dpd_summary["ead_cr"].map(lambda v: f"{v:.1f}"),
                textposition="outside",
            ),
            secondary_y=False,
        )
        fig_dpd.add_trace(
            go.Scatter(
                x=dpd_summary["dpd_bucket"].astype(str),
                y=dpd_summary["ead_share_pct"],
                name="EAD Share (%)",
                mode="lines+markers",
                line=dict(color=RISK_COLORS["amber"], width=2.5),
            ),
            secondary_y=True,
        )
        fig_dpd.update_layout(
            title="Delinquency Funnel (DPD Buckets)",
            height=360,
            margin=dict(t=45, b=30, l=20, r=20),
            legend=dict(orientation="h", y=1.08),
        )
        fig_dpd.update_yaxes(title_text="EAD (INR Cr)", secondary_y=False)
        fig_dpd.update_yaxes(title_text="Portfolio Share (%)", secondary_y=True)
        st.plotly_chart(fig_dpd, width="stretch")

    with col_right:
        prod_summary = build_segment_summary(df, "product_type")
        fig_prod = make_subplots(specs=[[{"secondary_y": True}]])
        fig_prod.add_trace(
            go.Bar(
                x=prod_summary["product_type"],
                y=prod_summary["ead_cr"],
                name="EAD (INR Cr)",
                marker_color=RISK_COLORS["teal"],
            ),
            secondary_y=False,
        )
        fig_prod.add_trace(
            go.Scatter(
                x=prod_summary["product_type"],
                y=prod_summary["npa_rate_pct"],
                name="90+ NPA Rate (%)",
                mode="lines+markers",
                line=dict(color=RISK_COLORS["crimson"], width=2.5),
            ),
            secondary_y=True,
        )
        fig_prod.update_layout(
            title="Product Mix: Exposure vs 90+ NPA Rate",
            height=360,
            margin=dict(t=45, b=30, l=20, r=20),
            legend=dict(orientation="h", y=1.08),
        )
        fig_prod.update_yaxes(title_text="EAD (INR Cr)", secondary_y=False)
        fig_prod.update_yaxes(title_text="NPA Rate (%)", secondary_y=True)
        st.plotly_chart(fig_prod, width="stretch")

    col_m1, col_m2 = st.columns([1.15, 1.0])
    with col_m1:
        matrix = build_foir_cibil_matrix(df)
        fig_heat = go.Figure(
            data=go.Heatmap(
                z=matrix.values,
                x=matrix.columns.tolist(),
                y=matrix.index.tolist(),
                colorscale="YlOrRd",
                text=np.round(matrix.values, 1),
                texttemplate="%{text}%",
                colorbar=dict(title="NPA %"),
            )
        )
        fig_heat.update_layout(
            title="Policy Risk Matrix: FOIR Band vs CIBIL Band (NPA %)",
            height=360,
            margin=dict(t=45, b=30, l=20, r=20),
            xaxis_title="CIBIL Score Band",
            yaxis_title="Post-Loan FOIR Band",
        )
        st.plotly_chart(fig_heat, width="stretch")

    with col_m2:
        emp_summary = build_segment_summary(df, "employment_type")
        fig_emp = px.bar(
            emp_summary,
            x="employment_type",
            y="npa_rate_pct",
            color="npv_loss_cr",
            color_continuous_scale="Reds",
            text=emp_summary["npa_rate_pct"].map(lambda v: f"{v:.1f}%"),
            title="NPA Rate & Realized NPV Loss by Employment Segment",
            labels={
                "employment_type": "Employment Type",
                "npa_rate_pct": "90+ NPA Rate (%)",
                "npv_loss_cr": "NPV Loss (Cr)",
            },
        )
        fig_emp.update_traces(textposition="outside")
        fig_emp.update_layout(height=360, margin=dict(t=45, b=30, l=20, r=20))
        st.plotly_chart(fig_emp, width="stretch")


def render_vintage_woe_tab(df: pd.DataFrame) -> None:
    vintage_df = build_vintage_cohorts(df)

    fig_vin = make_subplots(specs=[[{"secondary_y": True}]])
    fig_vin.add_trace(
        go.Bar(
            x=vintage_df["vintage_month"],
            y=vintage_df["disbursed_cr"],
            name="Disbursed (INR Cr)",
            marker_color="rgba(30, 58, 95, 0.35)",
        ),
        secondary_y=False,
    )
    fig_vin.add_trace(
        go.Scatter(
            x=vintage_df["vintage_month"],
            y=vintage_df["npa_rate_pct"],
            name="Account NPA (%)",
            mode="lines+markers",
            line=dict(color=RISK_COLORS["crimson"], width=2.4),
            customdata=np.stack([vintage_df["mob"], vintage_df["avg_cibil"]], axis=-1),
            hovertemplate="Vintage: %{x}<br>NPA: %{y:.2f}%<br>Avg MOB: %{customdata[0]:.1f}<br>Avg CIBIL: %{customdata[1]:.0f}<extra></extra>",
        ),
        secondary_y=True,
    )
    fig_vin.add_trace(
        go.Scatter(
            x=vintage_df["vintage_month"],
            y=vintage_df["ead_npa_rate_pct"],
            name="EAD-Weighted NPA (%)",
            mode="lines",
            line=dict(color=RISK_COLORS["amber"], width=2.0, dash="dash"),
        ),
        secondary_y=True,
    )
    fig_vin.update_layout(
        title="Origination Vintage Cohorts: Disbursal Volume vs Seasoned NPA Rate",
        height=370,
        margin=dict(t=45, b=30, l=20, r=20),
        legend=dict(orientation="h", y=1.08),
    )
    fig_vin.update_yaxes(title_text="Disbursed (INR Cr)", secondary_y=False)
    fig_vin.update_yaxes(title_text="NPA Rate (%)", secondary_y=True)
    st.plotly_chart(fig_vin, width="stretch")

    st.divider()
    iv_ranking, woe_tables = cached_iv_analysis(df)

    col_iv, col_woe = st.columns([0.95, 1.25])
    with col_iv:
        fig_iv = px.bar(
            iv_ranking.sort_values("iv", ascending=True),
            x="iv",
            y="feature",
            color="predictive_power",
            orientation="h",
            title="Origination Feature Information Value (IV)",
            color_discrete_map={
                "Very Strong": RISK_COLORS["crimson"],
                "Strong": RISK_COLORS["navy"],
                "Medium": RISK_COLORS["teal"],
                "Weak": RISK_COLORS["amber"],
                "Unpredictive": "#94A3B8",
            },
            labels={"iv": "Information Value (IV)", "feature": "Origination Feature", "predictive_power": "Power"},
        )
        fig_iv.add_vline(x=0.10, line_dash="dot", line_color="#64748B")
        fig_iv.add_vline(x=0.30, line_dash="dash", line_color="#475569")
        fig_iv.update_layout(height=440, margin=dict(t=45, b=25, l=10, r=15))
        st.plotly_chart(fig_iv, width="stretch")

    with col_woe:
        selected_feat = st.selectbox(
            "Inspect Weight of Evidence (WoE) & Bin Default Rate",
            options=iv_ranking["feature"].tolist(),
            index=0,
        )
        woe_df = woe_tables[selected_feat]
        feat_iv = float(iv_ranking.loc[iv_ranking["feature"] == selected_feat, "iv"].iloc[0])

        fig_woe = make_subplots(specs=[[{"secondary_y": True}]])
        fig_woe.add_trace(
            go.Bar(
                x=woe_df["bin"],
                y=woe_df["total"],
                name="Loan Count",
                marker_color="rgba(71, 85, 105, 0.35)",
            ),
            secondary_y=False,
        )
        fig_woe.add_trace(
            go.Scatter(
                x=woe_df["bin"],
                y=woe_df["woe"],
                name="WoE (+ = Safer)",
                mode="lines+markers",
                line=dict(color=RISK_COLORS["navy"], width=2.4),
            ),
            secondary_y=True,
        )
        fig_woe.add_trace(
            go.Scatter(
                x=woe_df["bin"],
                y=woe_df["bad_rate_pct"],
                name="Default Rate (%)",
                mode="lines+markers",
                line=dict(color=RISK_COLORS["crimson"], width=2.0, dash="dot"),
            ),
            secondary_y=True,
        )
        fig_woe.update_layout(
            title=f"WoE & Default Curve: {selected_feat} (IV = {feat_iv:.4f})",
            height=340,
            margin=dict(t=45, b=25, l=15, r=15),
            legend=dict(orientation="h", y=1.10),
        )
        fig_woe.update_yaxes(title_text="Account Count", secondary_y=False)
        fig_woe.update_yaxes(title_text="WoE / Default Rate (%)", secondary_y=True)
        st.plotly_chart(fig_woe, width="stretch")

        st.dataframe(
            woe_df[["bin", "total", "bad", "bad_rate_pct", "woe", "iv_contrib"]].style.format(
                {"bad_rate_pct": "{:.2f}%", "woe": "{:+.3f}", "iv_contrib": "{:.4f}"}
            ),
            width="stretch",
            hide_index=True,
            height=210,
        )

    with st.expander("Vintage Cohort Performance Table"):
        st.dataframe(
            vintage_df.style.format(
                {
                    "mob": "{:.1f}",
                    "disbursed_cr": "{:.2f}",
                    "ead_cr": "{:.2f}",
                    "npa_rate_pct": "{:.2f}%",
                    "ead_npa_rate_pct": "{:.2f}%",
                    "loss_rate_pct": "{:.2f}%",
                    "avg_cibil": "{:.0f}",
                    "avg_foir_pct": "{:.1f}%",
                }
            ),
            width="stretch",
            hide_index=True,
        )


def render_model_diagnostics_tab(artifact: dict) -> None:
    m = artifact["metrics"]
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Holdout ROC-AUC", f"{m['roc_auc']:.4f}", f"Gini: {m['gini']:.4f}")
    c2.metric("KS Statistic", f"{m['ks_stat']:.4f}", f"Val Rows: {m['val_rows']:,}")
    c3.metric("PR-AUC", f"{m['pr_auc']:.4f}", f"Base NPA: {m['val_npa_pct']:.2f}%")
    c4.metric("Brier Score", f"{m['brier_score']:.4f}", "Probability calibration")
    c5.metric("OOT ROC-AUC", f"{m['oot_roc_auc']:.4f}", f"OOT KS: {m['oot_ks_stat']:.4f}")
    c6.metric("Optimal Cutoff PD", f"{artifact['cutoff_prob']:.1%}", "Max net portfolio value")

    col_roc, col_cal = st.columns(2)
    with col_roc:
        roc_data = artifact["roc_curve"]
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=roc_data["fpr"],
                y=roc_data["tpr"],
                mode="lines",
                name=f"XGBoost (AUC={m['roc_auc']:.3f})",
                line=dict(color=RISK_COLORS["navy"], width=2.5),
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Baseline",
                line=dict(color="#94A3B8", dash="dash"),
            )
        )
        fig_roc.update_layout(
            title="Holdout ROC Curve (Originating Features Only)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=340,
            margin=dict(t=45, b=30, l=20, r=20),
        )
        st.plotly_chart(fig_roc, width="stretch")

    with col_cal:
        cal = artifact["calibration"]
        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Scatter(
                x=cal["prob_pred"],
                y=cal["prob_true"],
                mode="lines+markers",
                name="Observed vs Predicted PD",
                line=dict(color=RISK_COLORS["teal"], width=2.5),
            )
        )
        fig_cal.add_trace(
            go.Scatter(
                x=[0, max(cal["prob_pred"] + [0.4])],
                y=[0, max(cal["prob_pred"] + [0.4])],
                mode="lines",
                name="Perfect Calibration",
                line=dict(color="#94A3B8", dash="dash"),
            )
        )
        fig_cal.update_layout(
            title="PD Calibration Reliability (Decile Bins)",
            xaxis_title="Mean Predicted PD",
            yaxis_title="Observed Default Rate",
            height=340,
            margin=dict(t=45, b=30, l=20, r=20),
        )
        st.plotly_chart(fig_cal, width="stretch")

    st.subheader("Cutoff Probability & Portfolio Economics")
    t_df = artifact["threshold_curve"]
    chosen_cutoff = st.slider(
        "Policy PD Cutoff (Approve applications below cutoff)",
        min_value=float(t_df["cutoff_prob"].min()),
        max_value=float(t_df["cutoff_prob"].max()),
        value=float(artifact["cutoff_prob"]),
        step=0.01,
        format="%.2f",
    )
    nearest_row = t_df.iloc[(t_df["cutoff_prob"] - chosen_cutoff).abs().argsort().iloc[0]]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Approval Rate", f"{nearest_row['approval_rate_pct']:.1f}%")
    k2.metric("Bad Capture Rate", f"{nearest_row['bad_capture_rate_pct']:.1f}%")
    k3.metric("Approved Book NPA", f"{nearest_row['approved_npa_rate_pct']:.2f}%")
    k4.metric("Holdout Net Value", f"INR {nearest_row['net_value_cr']:.2f} Cr")

    fig_thresh = make_subplots(specs=[[{"secondary_y": True}]])
    fig_thresh.add_trace(
        go.Scatter(
            x=t_df["cutoff_prob"],
            y=t_df["net_value_cr"],
            name="Net Risk-Adjusted Value (INR Cr)",
            mode="lines",
            line=dict(color=RISK_COLORS["emerald"], width=2.8),
        ),
        secondary_y=False,
    )
    fig_thresh.add_trace(
        go.Scatter(
            x=t_df["cutoff_prob"],
            y=t_df["approval_rate_pct"],
            name="Approval Rate (%)",
            mode="lines",
            line=dict(color=RISK_COLORS["navy"], width=2.0),
        ),
        secondary_y=True,
    )
    fig_thresh.add_trace(
        go.Scatter(
            x=t_df["cutoff_prob"],
            y=t_df["bad_capture_rate_pct"],
            name="Bad Capture (%)",
            mode="lines",
            line=dict(color=RISK_COLORS["crimson"], width=2.0, dash="dot"),
        ),
        secondary_y=True,
    )
    fig_thresh.add_vline(x=chosen_cutoff, line_dash="dash", line_color=RISK_COLORS["amber"])
    fig_thresh.update_layout(
        title="Threshold Sweep: Net Contribution vs Approval & Bad Capture",
        xaxis_title="PD Cutoff Threshold",
        height=350,
        margin=dict(t=45, b=30, l=20, r=20),
        legend=dict(orientation="h", y=1.08),
    )
    fig_thresh.update_yaxes(title_text="Net Value (INR Cr)", secondary_y=False)
    fig_thresh.update_yaxes(title_text="Rate (%)", secondary_y=True)
    st.plotly_chart(fig_thresh, width="stretch")

    st.subheader("Global SHAP Feature Importance")
    shap_global = artifact["shap_global"].head(15).sort_values("mean_abs_shap", ascending=True)
    fig_shap = px.bar(
        shap_global,
        x="mean_abs_shap",
        y="feature",
        color="risk_direction",
        orientation="h",
        color_discrete_map={"Increases PD": RISK_COLORS["crimson"], "Reduces PD": RISK_COLORS["navy"]},
        title="Top 15 Origination Risk Drivers (Mean |SHAP Log-Odds|)",
        labels={"mean_abs_shap": "Mean |SHAP|", "feature": "Model Feature", "risk_direction": "Direction"},
    )
    fig_shap.update_layout(height=420, margin=dict(t=45, b=25, l=15, r=15))
    st.plotly_chart(fig_shap, width="stretch")


def main() -> None:
    st.title("Retail Credit Risk & Loan Default Analytics")
    st.caption("Indian retail lending portfolio monitoring, WoE/IV diagnostics, and leak-free XGBoost PD model.")

    if not DATA_PATH.exists() or not MODEL_PATH.exists():
        st.error(
            "Required portfolio data or model artifact not found.\n\n"
            "Run:\n"
            "`python -m src.data_generator`\n"
            "`python -m src.train_model`"
        )
        st.stop()

    df = load_portfolio(DATA_PATH)
    artifact = load_model_artifact(MODEL_PATH)

    tab_overview, tab_vintage, tab_model = st.tabs(
        [
            "Portfolio Overview",
            "Vintage & WoE / IV",
            "Model Diagnostics & SHAP",
        ]
    )

    with tab_overview:
        render_overview_tab(df)
    with tab_vintage:
        render_vintage_woe_tab(df)
    with tab_model:
        render_model_diagnostics_tab(artifact)


if __name__ == "__main__":
    main()
