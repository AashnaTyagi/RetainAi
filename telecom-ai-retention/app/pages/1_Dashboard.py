import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from loaders import load_business_findings, load_metrics
from ui import PALETTE, apply_theme, render_hero, render_section_title, style_plotly

st.set_page_config(page_title="Dashboard — RetainAI", page_icon="📊", layout="wide")
apply_theme()

metrics = load_metrics()
findings = load_business_findings()

overview = findings["overview"]
top_decile = findings["top_decile_targeting"]

render_hero(
    title="Executive Retention Dashboard",
    subtitle="Live view of customer churn exposure, production model quality, and top-decile retention upside.",
    badge="KPI Overview",
)

render_section_title("Business KPIs")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Customers", f"{overview['total_customers']:,}")
c2.metric("Churned Customers", f"{overview['churned_customers']:,}")
c3.metric("Monthly Revenue Lost", f"${overview['monthly_revenue_lost']:,.0f}")
c4.metric("Annualized Revenue Lost", f"${overview['annualized_revenue_lost']:,.0f}")

render_section_title("Production Model Performance")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
c2.metric("Precision", f"{metrics['precision']:.1%}")
c3.metric("Recall", f"{metrics['recall']:.1%}")
c4.metric("ROC AUC", f"{metrics['roc_auc']:.3f}")

render_section_title("Retention Opportunity (Top Decile)")
c1, c2, c3 = st.columns(3)
c1.metric("Churn Capture Rate", f"{top_decile['capture_rate']:.0%}")
c2.metric("Lift Over Random", f"{top_decile['lift_over_random']:.2f}x")
c3.metric("Addressable Monthly Revenue", f"${top_decile['addressable_monthly_revenue']:,.0f}")

st.markdown("---")

col_a, col_b = st.columns(2)

with col_a:
    render_section_title("Churn Rate by Contract Type")
    contract_df = findings["risk_by_contract"]
    fig = px.bar(
        contract_df,
        x="segment",
        y="churn_rate",
        text_auto=".1%",
        labels={"segment": "Contract Type", "churn_rate": "Churn Rate"},
        color="churn_rate",
        color_continuous_scale=["#22D3EE", "#F59E0B", "#EF4444"],
    )
    fig.update_layout(yaxis_tickformat=".0%", coloraxis_showscale=False)
    fig.update_traces(textposition="outside", marker_line_width=0)
    st.plotly_chart(style_plotly(fig, height=360), width="stretch", key="dash_churn_by_contract")

with col_b:
    render_section_title("Monthly Revenue by Customer Segment")
    seg_df = findings["customer_segments"]
    fig = px.pie(
        seg_df,
        names="segment",
        values="monthly_revenue",
        hole=0.52,
        color_discrete_sequence=PALETTE,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(style_plotly(fig, height=360), width="stretch", key="dash_revenue_pie")

st.caption(
    "Figures come from the validated offline analysis in `notebooks/Analysis.ipynb` "
    "(Phases 4, 6, 8, 9) and the latest production training run in `models/metrics.json`."
)
