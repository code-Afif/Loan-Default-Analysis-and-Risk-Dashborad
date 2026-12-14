# Loan Default Analysis & Credit Risk Dashboard

Internal credit risk analytics, vintage cohort monitoring, and leak-free Probability of Default (PD) modeling for an Indian retail loan book.

## Workspace Structure

```text
├── data/
│   └── raw/                  # Generated synthetic portfolio CSV
├── models/
│   └── default_model.joblib  # Fitted pipeline, cutoff threshold, validation metrics & SHAP
├── src/
│   ├── __init__.py
│   ├── data_generator.py     # Synthetic Indian retail loan book generator
│   ├── eda_metrics.py        # Portfolio KPIs, vintage cohorts, WoE & IV engine
│   └── train_model.py        # Leak-free pipeline, XGBoost training, SHAP & threshold tuning
├── app.py                    # Streamlit risk dashboard
└── requirements.txt
```

## Setup & Execution

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt

python -m src.data_generator
python -m src.train_model
streamlit run app.py
```

## Risk Methodology

- **Portfolio Simulation (`src/data_generator.py`):** Generates 15,000 retail loans across Personal Loans, Two-Wheelers, Consumer Durables, and MSME Working Capital with Indian city tiers, CIBIL bands, reducing-balance EMIs, FOIR, NACH bounce history, MOB seasoning curves, and post-origination DPD/EAD/NPV loss tracking.
- **WoE & Information Value (`src/eda_metrics.py`):** Quantifies univariate predictive separation with Laplace-smoothed Weight of Evidence (`ln(% Non-Default / % Default)`) and Information Value across origination variables, preserving explicit `Missing` buckets.
- **Leak-Free PD Modeling (`src/train_model.py`):** Trains an `XGBClassifier` strictly on underwriting-time features inside a `scikit-learn` `ColumnTransformer` fit on training folds only. Post-origination variables (`dpd_bucket`, `max_dpd`, `ead_inr`, `npv_loss_inr`, `months_on_book`) are explicitly barred from the feature matrix.
- **Economic Cutoff & Explainability:** Sweeps PD cutoffs against unit interest margin vs. realized NPV loss to select `cutoff_prob`, and attaches global SHAP explanations.
