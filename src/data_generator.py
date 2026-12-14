from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = ROOT_DIR / "data" / "raw" / "loan_portfolio.csv"

PRODUCT_CONFIG = {
    "Personal Loan": {
        "weight": 0.42,
        "base_rate": 14.5,
        "amt_mean_log": 12.2,
        "amt_sigma": 0.60,
        "tenures": [12, 24, 36, 48],
        "secured": False,
        "base_lgd": 0.78,
    },
    "Two-Wheeler": {
        "weight": 0.22,
        "base_rate": 12.8,
        "amt_mean_log": 11.35,
        "amt_sigma": 0.30,
        "tenures": [12, 18, 24, 36],
        "secured": True,
        "base_lgd": 0.48,
    },
    "Consumer Durable": {
        "weight": 0.20,
        "base_rate": 15.2,
        "amt_mean_log": 10.65,
        "amt_sigma": 0.45,
        "tenures": [6, 9, 12, 18],
        "secured": False,
        "base_lgd": 0.82,
    },
    "MSME Working Capital": {
        "weight": 0.16,
        "base_rate": 13.6,
        "amt_mean_log": 13.05,
        "amt_sigma": 0.55,
        "tenures": [24, 36, 48, 60],
        "secured": True,
        "base_lgd": 0.52,
    },
}

CITY_TIERS = {
    "Tier-1": ["Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Pune", "Chennai"],
    "Tier-2": ["Jaipur", "Ahmedabad", "Lucknow", "Indore", "Kochi", "Chandigarh", "Surat"],
    "Tier-3": ["Nagpur", "Bhopal", "Coimbatore", "Vadodara", "Patna", "Visakhapatnam"],
}


def _compute_emi(principal: np.ndarray, annual_rate_pct: np.ndarray, tenure_months: np.ndarray) -> np.ndarray:
    monthly_rate = annual_rate_pct / 1200.0
    factor = np.power(1.0 + monthly_rate, tenure_months)
    return principal * monthly_rate * factor / np.maximum(factor - 1.0, 1e-9)


def _seasoning_multiplier(mob: np.ndarray) -> np.ndarray:
    """Cumulative hazard scaling by months-on-book; retail defaults accelerate between 4 and 15 MOB."""
    return 1.0 / (1.0 + np.exp(-(mob - 7.5) / 2.8))


def generate_loan_book(
    n_loans: int = 15_000,
    seed: int = 42,
    snapshot_date: str = "2026-12-01",
) -> pd.DataFrame:
    """Generate a synthetic Indian retail loan portfolio with origination and performance attributes."""
    rng = np.random.default_rng(seed)
    fake = Faker("en_IN")
    Faker.seed(seed)

    snap_ts = pd.Timestamp(snapshot_date)
    vintage_months = pd.date_range(end=snap_ts - pd.DateOffset(months=5), periods=24, freq="MS")
    vintage_weights = np.linspace(0.75, 1.25, len(vintage_months))
    vintage_weights /= vintage_weights.sum()

    orig_month_idx = rng.choice(len(vintage_months), size=n_loans, p=vintage_weights)
    orig_month_starts = vintage_months[orig_month_idx]
    day_offsets = rng.integers(0, 28, size=n_loans)
    origination_dates = orig_month_starts + pd.to_timedelta(day_offsets, unit="D")
    mob = ((snap_ts.year - origination_dates.year) * 12 + (snap_ts.month - origination_dates.month)).to_numpy()

    tier_choices = rng.choice(["Tier-1", "Tier-2", "Tier-3"], size=n_loans, p=[0.46, 0.34, 0.20])
    cities = np.array([rng.choice(CITY_TIERS[t]) for t in tier_choices])

    products = list(PRODUCT_CONFIG.keys())
    product_probs = [PRODUCT_CONFIG[p]["weight"] for p in products]
    product_type = rng.choice(products, size=n_loans, p=product_probs)

    employment_type = rng.choice(
        ["Salaried", "Self-Employed", "MSME Proprietor", "Gig / Contractual"],
        size=n_loans,
        p=[0.54, 0.22, 0.14, 0.10],
    )
    age = np.clip(rng.normal(34.5, 8.2, size=n_loans).round().astype(int), 21, 62)

    tier_income_mult = np.select(
        [tier_choices == "Tier-1", tier_choices == "Tier-2"],
        [1.24, 1.00],
        default=0.84,
    )
    emp_income_mult = np.select(
        [
            employment_type == "Salaried",
            employment_type == "MSME Proprietor",
            employment_type == "Self-Employed",
        ],
        [1.12, 1.28, 0.98],
        default=0.72,
    )
    monthly_income_inr = np.clip(
        rng.lognormal(mean=10.75, sigma=0.48, size=n_loans) * tier_income_mult * emp_income_mult,
        15_000,
        450_000,
    ).round(-2)

    income_z = (np.log(monthly_income_inr) - 10.85) / 0.55
    emp_cibil_shift = np.where(employment_type == "Salaried", 18.0, np.where(employment_type == "Gig / Contractual", -28.0, -6.0))
    cibil_score = np.clip(
        722.0 + 24.0 * income_z + emp_cibil_shift + rng.normal(0, 48, size=n_loans),
        520,
        875,
    ).round().astype(int)

    # Mild right-skew in bureau enquiries among thinner/stressed credit profiles
    enquiry_rate = np.clip(1.1 + np.maximum(710 - cibil_score, 0) / 55.0, 0.6, 5.5)
    bureau_enquiries_6m = rng.poisson(enquiry_rate).astype(int)

    bank_vintage_months = np.clip(
        (age - 19) * 3.2 + rng.normal(0, 18, size=n_loans),
        3,
        240,
    ).round().astype(int)

    # Prior NACH/ECS bounce count correlates inversely with bureau score
    bounce_prob = np.clip(0.06 + np.maximum(730 - cibil_score, 0) / 450.0, 0.03, 0.55)
    bounce_count_12m = rng.binomial(3, bounce_prob).astype(int)

    loan_amount_inr = np.zeros(n_loans, dtype=float)
    tenure_months = np.zeros(n_loans, dtype=int)
    interest_rate_pct = np.zeros(n_loans, dtype=float)
    ltv_pct = np.full(n_loans, np.nan, dtype=float)
    base_lgd = np.zeros(n_loans, dtype=float)

    for prod, cfg in PRODUCT_CONFIG.items():
        mask = product_type == prod
        count = int(mask.sum())
        if count == 0:
            continue

        raw_amt = rng.lognormal(mean=cfg["amt_mean_log"], sigma=cfg["amt_sigma"], size=count)
        # Income caps realistic ticket size without creating zero-variance collinearity
        income_cap = monthly_income_inr[mask] * (22.0 if cfg["secured"] else 12.0)
        loan_amount_inr[mask] = np.clip(np.minimum(raw_amt, income_cap), 15_000, 3_500_000).round(-3)
        tenure_months[mask] = rng.choice(cfg["tenures"], size=count)

        cibil_spread = np.maximum(760 - cibil_score[mask], 0) * 0.032
        emp_spread = np.where(employment_type[mask] == "Gig / Contractual", 1.8, 0.0)
        interest_rate_pct[mask] = np.clip(
            cfg["base_rate"] + cibil_spread + emp_spread + rng.normal(0, 0.75, size=count),
            9.5,
            28.0,
        ).round(2)

        if cfg["secured"]:
            ltv_pct[mask] = np.clip(rng.normal(76.0, 9.5, size=count), 45.0, 95.0).round(1)
        base_lgd[mask] = cfg["base_lgd"]

    emi_inr = _compute_emi(loan_amount_inr, interest_rate_pct, tenure_months).round(0)
    existing_emi_ratio = np.clip(rng.beta(2.1, 6.8, size=n_loans) * 0.65, 0.0, 0.55)
    existing_emi_inr = (monthly_income_inr * existing_emi_ratio).round(0)
    foir = np.clip((existing_emi_inr + emi_inr) / monthly_income_inr, 0.08, 0.85).round(4)

    # Intentional missingness in secondary underwriting fields to reflect real bureau/KYC gaps
    missing_vintage = rng.random(n_loans) < 0.025
    bank_vintage_col = bank_vintage_months.astype(float)
    bank_vintage_col[missing_vintage] = np.nan

    # Latent structural log-odds of default at origination
    cibil_risk = np.maximum(730 - cibil_score, 0) * 0.0155 - np.maximum(cibil_score - 760, 0) * 0.008
    # RBI retail unsecured lending typically sees sharp delinquency spikes past 45% FOIR
    foir_risk = np.where(foir <= 0.45, (foir - 0.30) * 2.2, 0.33 + (foir - 0.45) * 6.8)
    enquiry_risk = np.maximum(bureau_enquiries_6m - 2, 0) * 0.24
    bounce_risk = bounce_count_12m * 0.58
    ltv_risk = np.where(np.isnan(ltv_pct), 0.22, np.maximum(ltv_pct - 75.0, 0) * 0.032)
    emp_risk = np.select(
        [
            employment_type == "Gig / Contractual",
            employment_type == "Self-Employed",
            employment_type == "MSME Proprietor",
        ],
        [0.42, 0.18, 0.12],
        default=-0.18,
    )
    prod_risk = np.select(
        [
            product_type == "Consumer Durable",
            product_type == "Personal Loan",
            product_type == "MSME Working Capital",
        ],
        [0.16, 0.10, -0.05],
        default=-0.22,
    )
    # Festive-season acquisition surges (Oct-Nov) and 2025 mid-cycle growth push carry elevated risk
    festive_cohort = origination_dates.month.isin([10, 11]).astype(float) * 0.22
    mid_2025_surge = (
        (origination_dates >= "2025-04-01") & (origination_dates <= "2025-09-30")
    ).astype(float) * 0.26

    logit_pd = (
        -3.55
        + cibil_risk
        + foir_risk
        + enquiry_risk
        + bounce_risk
        + ltv_risk
        + emp_risk
        + prod_risk
        + festive_cohort
        + mid_2025_surge
        + np.where((foir > 0.50) & (cibil_score < 680), 0.45, 0.0)
    )
    ultimate_pd = 1.0 / (1.0 + np.exp(-logit_pd))
    realized_pd = np.clip(ultimate_pd * _seasoning_multiplier(mob), 0.002, 0.92)
    default_flag = rng.binomial(1, realized_pd).astype(int)

    # Post-origination performance attributes (must be excluded from model features)
    amort_progress = np.clip(mob / tenure_months, 0.05, 0.96)
    # Defaulted accounts freeze amortization earlier in lifecycle
    eff_progress = np.where(default_flag == 1, amort_progress * rng.uniform(0.25, 0.72, size=n_loans), amort_progress)
    ead_inr = np.maximum(loan_amount_inr * (1.0 - eff_progress * 0.82), 2_500.0).round(0)

    max_dpd = np.where(
        default_flag == 1,
        rng.integers(91, 210, size=n_loans),
        np.where(
            rng.random(n_loans) < np.clip(realized_pd * 1.4, 0.04, 0.35),
            rng.integers(1, 89, size=n_loans),
            0,
        ),
    )

    dpd_bucket = np.select(
        [
            max_dpd == 0,
            max_dpd <= 30,
            max_dpd <= 60,
            max_dpd <= 90,
        ],
        [
            "Current (0)",
            "SMA-0 (1-30)",
            "SMA-1 (31-60)",
            "SMA-2 (61-90)",
        ],
        default="NPA (90+)",
    )

    # LGD discounted for 12-month collection lag at ~11% cost of funds
    lgd_realized = np.clip(base_lgd + rng.normal(0, 0.08, size=n_loans), 0.20, 0.95)
    npv_loss_inr = np.where(default_flag == 1, ead_inr * lgd_realized, 0.0).round(0)

    cibil_band = np.select(
        [cibil_score < 650, cibil_score < 700, cibil_score < 750],
        ["<650 Subprime", "650-699 Near-Prime", "700-749 Prime"],
        default="750+ Super-Prime",
    )

    # Sample synthetic customer IDs & names via Faker for operational drilldowns
    customer_names = [fake.name() for _ in range(n_loans)]
    vintage_str = origination_dates.strftime("%Y-%m")
    loan_ids = [f"LN-{v.replace('-', '')}-{i + 1:05d}" for i, v in enumerate(vintage_str)]

    df = pd.DataFrame(
        {
            "loan_id": loan_ids,
            "customer_name": customer_names,
            "origination_date": origination_dates.strftime("%Y-%m-%d"),
            "vintage_month": vintage_str,
            "months_on_book": mob,
            "city": cities,
            "city_tier": tier_choices,
            "product_type": product_type,
            "employment_type": employment_type,
            "age": age,
            "monthly_income_inr": monthly_income_inr,
            "cibil_score": cibil_score,
            "cibil_band": cibil_band,
            "existing_emi_inr": existing_emi_inr,
            "loan_amount_inr": loan_amount_inr,
            "tenure_months": tenure_months,
            "interest_rate_pct": interest_rate_pct,
            "emi_inr": emi_inr,
            "foir": foir,
            "ltv_pct": ltv_pct,
            "bureau_enquiries_6m": bureau_enquiries_6m,
            "bank_vintage_months": bank_vintage_col,
            "bounce_count_12m": bounce_count_12m,
            "dpd_bucket": dpd_bucket,
            "max_dpd": max_dpd,
            "ead_inr": ead_inr,
            "npv_loss_inr": npv_loss_inr,
            "default_flag": default_flag,
        }
    )
    return df.sort_values(["origination_date", "loan_id"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Indian retail loan book.")
    parser.add_argument("--n-loans", type=int, default=15_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_loan_book(n_loans=args.n_loans, seed=args.seed)
    df.to_csv(args.output, index=False)

    npa_rate = df["default_flag"].mean() * 100
    total_ead_cr = df["ead_inr"].sum() / 1e7
    print(f"Generated {len(df):,} loans -> {args.output} | NPA: {npa_rate:.2f}% | EAD: INR {total_ead_cr:.2f} Cr")


if __name__ == "__main__":
    main()
