from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CIBIL_BAND_ORDER = [
    "<650 Subprime",
    "650-699 Near-Prime",
    "700-749 Prime",
    "750+ Super-Prime",
]

DPD_BUCKET_ORDER = [
    "Current (0)",
    "SMA-0 (1-30)",
    "SMA-1 (31-60)",
    "SMA-2 (61-90)",
    "NPA (90+)",
]

FOIR_BAND_LABELS = ["<=30%", "30-40%", "40-45%", "45-55%", ">55%"]


@dataclass(frozen=True)
class PortfolioKPIs:
    total_loans: int
    disbursed_cr: float
    total_ead_cr: float
    npa_count: int
    npa_rate_pct: float
    ead_npa_rate_pct: float
    npv_loss_cr: float
    loss_rate_pct: float
    weighted_yield_pct: float
    avg_foir_pct: float
    median_cibil: float
    sma2_share_pct: float


def compute_portfolio_kpis(df: pd.DataFrame) -> PortfolioKPIs:
    """Compute headline portfolio volume, delinquency, and credit loss KPIs."""
    if df.empty:
        return PortfolioKPIs(0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    ead_total = float(df["ead_inr"].sum())
    npa_mask = df["default_flag"] == 1
    npa_ead = float(df.loc[npa_mask, "ead_inr"].sum())
    npv_loss = float(df["npv_loss_inr"].sum())
    weighted_yield = float((df["interest_rate_pct"] * df["ead_inr"]).sum() / max(ead_total, 1.0))

    return PortfolioKPIs(
        total_loans=int(len(df)),
        disbursed_cr=float(df["loan_amount_inr"].sum() / 1e7),
        total_ead_cr=ead_total / 1e7,
        npa_count=int(npa_mask.sum()),
        npa_rate_pct=float(df["default_flag"].mean() * 100.0),
        ead_npa_rate_pct=(npa_ead / max(ead_total, 1.0)) * 100.0,
        npv_loss_cr=npv_loss / 1e7,
        loss_rate_pct=(npv_loss / max(ead_total, 1.0)) * 100.0,
        weighted_yield_pct=weighted_yield,
        avg_foir_pct=float(df["foir"].mean() * 100.0),
        median_cibil=float(df["cibil_score"].median()),
        sma2_share_pct=float((df["dpd_bucket"] == "SMA-2 (61-90)").mean() * 100.0),
    )


def build_vintage_cohorts(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate origination vintage performance, seasoning (MOB), and loss severity."""
    grouped = (
        df.assign(
            npa_ead=np.where(df["default_flag"] == 1, df["ead_inr"], 0.0),
        )
        .groupby("vintage_month", as_index=False)
        .agg(
            loan_count=("loan_id", "count"),
            mob=("months_on_book", "mean"),
            disbursed_cr=("loan_amount_inr", lambda s: s.sum() / 1e7),
            ead_cr=("ead_inr", lambda s: s.sum() / 1e7),
            npa_ead=("npa_ead", "sum"),
            ead_inr=("ead_inr", "sum"),
            npv_loss_inr=("npv_loss_inr", "sum"),
            npa_rate_pct=("default_flag", lambda s: s.mean() * 100.0),
            avg_cibil=("cibil_score", "mean"),
            avg_foir_pct=("foir", lambda s: s.mean() * 100.0),
        )
        .sort_values("vintage_month")
    )
    grouped["ead_npa_rate_pct"] = (grouped["npa_ead"] / grouped["ead_inr"].clip(lower=1.0)) * 100.0
    grouped["loss_rate_pct"] = (grouped["npv_loss_inr"] / grouped["ead_inr"].clip(lower=1.0)) * 100.0
    return grouped.drop(columns=["npa_ead", "ead_inr", "npv_loss_inr"]).reset_index(drop=True)


def build_segment_summary(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Summarize portfolio exposure, NPA rate, and loss severity across a segment dimension."""
    summary = (
        df.assign(npa_ead=np.where(df["default_flag"] == 1, df["ead_inr"], 0.0))
        .groupby(group_col, as_index=False, observed=False)
        .agg(
            loans=("loan_id", "count"),
            ead_cr=("ead_inr", lambda s: s.sum() / 1e7),
            ead_inr=("ead_inr", "sum"),
            npa_ead=("npa_ead", "sum"),
            npv_loss_cr=("npv_loss_inr", lambda s: s.sum() / 1e7),
            npa_rate_pct=("default_flag", lambda s: s.mean() * 100.0),
            avg_yield_pct=("interest_rate_pct", "mean"),
            avg_foir_pct=("foir", lambda s: s.mean() * 100.0),
        )
    )
    summary["ead_npa_rate_pct"] = (summary["npa_ead"] / summary["ead_inr"].clip(lower=1.0)) * 100.0
    summary["ead_share_pct"] = (summary["ead_inr"] / max(summary["ead_inr"].sum(), 1.0)) * 100.0
    summary = summary.drop(columns=["npa_ead", "ead_inr"])

    if group_col == "cibil_band":
        summary[group_col] = pd.Categorical(summary[group_col], categories=CIBIL_BAND_ORDER, ordered=True)
        summary = summary.sort_values(group_col)
    elif group_col == "dpd_bucket":
        summary[group_col] = pd.Categorical(summary[group_col], categories=DPD_BUCKET_ORDER, ordered=True)
        summary = summary.sort_values(group_col)
    else:
        summary = summary.sort_values("ead_cr", ascending=False)

    return summary.reset_index(drop=True)


def build_foir_cibil_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-tabulate NPA rate (%) across FOIR bands and CIBIL score bands."""
    foir_band = pd.cut(
        df["foir"],
        bins=[0.0, 0.30, 0.40, 0.45, 0.55, 1.0],
        labels=FOIR_BAND_LABELS,
        include_lowest=True,
    )
    pivot = (
        df.assign(foir_band=foir_band)
        .pivot_table(
            index="foir_band",
            columns="cibil_band",
            values="default_flag",
            aggfunc=lambda s: s.mean() * 100.0,
            observed=False,
        )
        .reindex(index=FOIR_BAND_LABELS, columns=CIBIL_BAND_ORDER)
    )
    return pivot


def _iv_strength_label(iv: float) -> str:
    if iv < 0.02:
        return "Unpredictive"
    if iv < 0.10:
        return "Weak"
    if iv < 0.30:
        return "Medium"
    if iv < 0.50:
        return "Strong"
    return "Very Strong"


def compute_woe_iv(
    df: pd.DataFrame,
    feature: str,
    target_col: str = "default_flag",
    bins: int = 8,
) -> tuple[pd.DataFrame, float]:
    """
    Compute Weight of Evidence (WoE) and Information Value (IV) for one feature.

    Uses positive WoE = ln(% Non-Default / % Default) so higher WoE indicates lower
    credit risk. Applies +0.5 Laplace smoothing per bin to prevent division by zero.
    """
    series = df[feature]
    target = df[target_col].astype(int)

    if pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) > 10:
        non_null = series.dropna()
        binned = pd.qcut(non_null, q=min(bins, non_null.nunique()), duplicates="drop").astype(str)
        bucket = pd.Series("Missing", index=df.index, dtype="object")
        bucket.loc[non_null.index] = binned
    else:
        bucket = series.fillna("Missing").astype(str)

    table = (
        pd.DataFrame({"bin": bucket, "bad": target})
        .assign(good=lambda d: 1 - d["bad"])
        .groupby("bin", as_index=False)
        .agg(total=("bad", "count"), bad=("bad", "sum"), good=("good", "sum"))
    )

    total_good = max(table["good"].sum(), 1)
    total_bad = max(table["bad"].sum(), 1)
    k = len(table)

    # Smooth bin counts while normalizing against smoothed totals so distributions sum to 1
    dist_good = (table["good"] + 0.5) / (total_good + 0.5 * k)
    dist_bad = (table["bad"] + 0.5) / (total_bad + 0.5 * k)

    table["bad_rate_pct"] = (table["bad"] / table["total"].clip(lower=1)) * 100.0
    table["dist_good_pct"] = dist_good * 100.0
    table["dist_bad_pct"] = dist_bad * 100.0
    table["woe"] = np.log(dist_good / dist_bad)
    table["iv_contrib"] = (dist_good - dist_bad) * table["woe"]

    if pd.api.types.is_numeric_dtype(series) and series.nunique(dropna=True) > 10:
        # Sort interval strings cleanly by lower bound while keeping Missing at bottom
        def _sort_key(val: str) -> tuple[int, float]:
            if val == "Missing":
                return (1, float("inf"))
            left = val.split(",")[0].lstrip("([ ")
            try:
                return (0, float(left))
            except ValueError:
                return (0, 0.0)

        table = table.sort_values("bin", key=lambda s: s.map(_sort_key)).reset_index(drop=True)
    else:
        table = table.sort_values("bad_rate_pct", ascending=False).reset_index(drop=True)

    total_iv = float(table["iv_contrib"].sum())
    return table, total_iv


def compute_iv_ranking(
    df: pd.DataFrame,
    features: list[str],
    target_col: str = "default_flag",
    bins: int = 8,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Rank candidate origination features by Information Value and return WoE tables."""
    rows = []
    woe_tables: dict[str, pd.DataFrame] = {}

    for feat in features:
        woe_df, iv_val = compute_woe_iv(df, feat, target_col=target_col, bins=bins)
        woe_tables[feat] = woe_df
        rows.append(
            {
                "feature": feat,
                "iv": round(iv_val, 4),
                "predictive_power": _iv_strength_label(iv_val),
                "bins": len(woe_df),
            }
        )

    ranking = pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)
    return ranking, woe_tables
