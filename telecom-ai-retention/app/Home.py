import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loaders import load_business_findings, load_metrics
from ui import apply_theme, render_card, render_hero, render_section_title

st.set_page_config(
    page_title="RetainAI — Customer Retention Intelligence",
    page_icon="📡",
    layout="wide",
)
apply_theme()

metrics = load_metrics()
findings = load_business_findings()["overview"]

render_hero(
    title="RetainAI — Customer Retention Intelligence",
    subtitle=(
        "Predict churn before it happens, explain every risk score with SHAP, "
        "and convert predictions into prioritized retention actions that protect recurring revenue."
    ),
    badge="Production ML Platform",
)

render_section_title("Executive Snapshot")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Overall Churn Rate", f"{findings['overall_churn_rate']:.1%}")
col2.metric("Monthly Revenue Lost", f"${findings['monthly_revenue_lost']:,.0f}")
col3.metric("Model F1 Score", f"{metrics['f1_score']:.3f}")
col4.metric("Model ROC AUC", f"{metrics['roc_auc']:.3f}")

render_section_title("Why RetainAI")
st.markdown(
    f"Every month, **{findings['churned_customers']:,} of {findings['total_customers']:,} customers** "
    f"(**{findings['overall_churn_rate']:.1%}**) churn, putting roughly "
    f"**\\${findings['monthly_revenue_lost']:,.0f}/month** (**\\${findings['annualized_revenue_lost']:,.0f}/year**) "
    "in recurring revenue at risk."
)

c1, c2, c3 = st.columns(3)
with c1:
    render_card(
        "🧠",
        "Predict & Benchmark",
        "14 engineered business features, ADASYN class-imbalance handling, and a 10-model benchmark where Gradient Boosting won on F1 score.",
    )
with c2:
    render_card(
        "🔍",
        "Explain Every Decision",
        "Global and per-customer SHAP & LIME explanations reveal the exact churn drivers behind every single prediction — never a black box.",
    )
with c3:
    render_card(
        "🎯",
        "Act in Time",
        "Grounded retention recommendations, customer segmentation, bulk CSV scoring, and branded executive PDF reports ready for ops teams.",
    )
