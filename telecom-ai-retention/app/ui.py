"""Shared visual theme and UI helpers for the RetainAI Streamlit app."""

import plotly.graph_objects as go
import streamlit as st

BRAND_NAME = "RetainAI"
BRAND_TAGLINE = "Predict churn. Explain why. Act in time."

ACCENT = "#6366F1"
ACCENT_SOFT = "#818CF8"
CYAN = "#22D3EE"
SUCCESS = "#10B981"
WARNING = "#F59E0B"
DANGER = "#EF4444"
SURFACE = "#111827"
BORDER = "rgba(148, 163, 184, 0.16)"
MUTED = "#94A3B8"
TEXT = "#F1F5F9"

PALETTE = ["#6366F1", "#22D3EE", "#10B981", "#F59E0B", "#EC4899", "#A78BFA"]

_GLOBAL_CSS = """
<style>
    /* Global layout polish */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1280px;
    }

    /* Hide default Streamlit footer & auto multipage nav (replaced by grouped nav) */
    footer { visibility: hidden; }
    div[data-testid="stSidebarNav"] { display: none !important; }

    /* Sidebar shell */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0D1426 0%, #070B14 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.12);
    }
    section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {
        padding-top: 0.75rem !important;
    }

    /* Top brand header in sidebar */
    .retainai-sidebar-brand {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.55rem 0.65rem 1rem 0.65rem;
        margin-bottom: 0.45rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.14);
    }
    .retainai-logo-mark {
        width: 38px;
        height: 38px;
        border-radius: 11px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.15rem;
        background: linear-gradient(135deg, #6366F1 0%, #22D3EE 100%);
        box-shadow: 0 0 18px rgba(99, 102, 241, 0.45);
        flex-shrink: 0;
    }
    .retainai-brand-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #F8FAFC;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }
    .retainai-brand-sub {
        font-size: 0.72rem;
        color: #94A3B8;
        margin-top: 0.12rem;
    }

    /* Sidebar section micro-labels */
    .retainai-nav-group {
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #64748B;
        padding: 0.85rem 0.5rem 0.25rem 0.5rem;
        margin: 0;
    }

    /* Styled sidebar page links */
    section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {
        border-radius: 9px !important;
        padding: 0.42rem 0.6rem !important;
        margin: 1px 0 !important;
        transition: background-color 0.15s ease, color 0.15s ease !important;
    }
    section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover {
        background: rgba(99, 102, 241, 0.14) !important;
    }
    section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] p {
        font-size: 0.88rem !important;
        font-weight: 500 !important;
    }

    /* Sidebar status pill */
    .retainai-sidebar-status {
        margin-top: 1.25rem;
        padding: 0.65rem 0.8rem;
        border-radius: 10px;
        background: rgba(16, 185, 129, 0.08);
        border: 1px solid rgba(16, 185, 129, 0.24);
        font-size: 0.75rem;
        color: #A7F3D0;
    }
    .retainai-status-dot {
        display: inline-block;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #10B981;
        margin-right: 0.4rem;
        box-shadow: 0 0 8px #10B981;
    }

    /* Hero banner */
    .retainai-hero {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.18) 0%, rgba(34, 211, 238, 0.08) 55%, rgba(17, 24, 39, 0.92) 100%);
        border: 1px solid rgba(99, 102, 241, 0.28);
        border-radius: 16px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.5rem;
    }
    .retainai-badge {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: #C7D2FE;
        background: rgba(99, 102, 241, 0.2);
        border: 1px solid rgba(129, 140, 248, 0.35);
        margin-bottom: 0.65rem;
    }
    .retainai-hero h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .retainai-hero p {
        margin: 0.55rem 0 0 0;
        font-size: 1rem;
        color: #CBD5E1;
        max-width: 720px;
    }

    /* KPI Metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.55) 0%, rgba(17, 24, 39, 0.85) 100%);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        transition: border-color 0.2s ease, transform 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: rgba(99, 102, 241, 0.45);
        transform: translateY(-2px);
    }
    div[data-testid="stMetric"] label {
        color: #94A3B8 !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-size: 1.7rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }

    /* Feature / Info cards */
    .retainai-card {
        background: rgba(17, 24, 39, 0.82);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        height: 100%;
    }
    .retainai-card .card-icon {
        font-size: 1.35rem;
        margin-bottom: 0.5rem;
    }
    .retainai-card h4 {
        margin: 0 0 0.4rem 0;
        color: #F8FAFC;
        font-size: 1rem;
        font-weight: 600;
    }
    .retainai-card p {
        margin: 0;
        color: #94A3B8;
        font-size: 0.88rem;
        line-height: 1.5;
    }

    /* Section eyebrow */
    .retainai-section-title {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #818CF8;
        margin: 1.25rem 0 0.65rem 0;
    }

    /* Form card */
    div[data-testid="stForm"] {
        background: rgba(17, 24, 39, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 16px;
        padding: 1.5rem 1.5rem 1.25rem 1.5rem;
    }

    /* Primary buttons */
    button[kind="primary"] {
        border-radius: 10px !important;
        font-weight: 600 !important;
        border: none !important;
        background: linear-gradient(90deg, #6366F1 0%, #4F46E5 100%) !important;
    }
    button[kind="primary"]:hover {
        filter: brightness(1.08);
    }

    /* Subtle divider */
    hr {
        border-color: rgba(148, 163, 184, 0.14) !important;
        margin: 1.5rem 0 !important;
    }
</style>
"""


def _nav_link(page: str, label: str, icon: str) -> None:
    """Render a sidebar page link; gracefully no-ops when a page is loaded
    standalone under Streamlit's AppTest without a multipage URL context."""
    try:
        st.page_link(page, label=label, icon=icon)
    except (KeyError, st.errors.StreamlitAPIException):
        pass


def _render_sidebar() -> None:
    """Render RetainAI brand header on top and clean grouped navigation."""
    with st.sidebar:
        st.markdown(
            """
            <div class="retainai-sidebar-brand">
                <div class="retainai-logo-mark">📡</div>
                <div>
                    <div class="retainai-brand-title">RetainAI</div>
                    <div class="retainai-brand-sub">Retention Intelligence</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<p class="retainai-nav-group">Overview</p>', unsafe_allow_html=True)
        _nav_link("Home.py", label="Home", icon="🏠")
        _nav_link("pages/1_Dashboard.py", label="Dashboard", icon="📊")
        _nav_link("pages/2_EDA.py", label="Exploratory Analysis", icon="🔎")

        st.markdown('<p class="retainai-nav-group">Predict & Explain</p>', unsafe_allow_html=True)
        _nav_link("pages/3_Model_Comparison.py", label="Model Comparison", icon="🏆")
        _nav_link("pages/4_Customer_Prediction.py", label="Customer Prediction", icon="🔮")
        _nav_link("pages/5_Explain_Prediction.py", label="Explain Prediction", icon="🧠")
        _nav_link("pages/10_Batch_Prediction.py", label="Batch CSV Prediction", icon="📁")

        st.markdown('<p class="retainai-nav-group">Strategy</p>', unsafe_allow_html=True)
        _nav_link("pages/6_Business_Insights.py", label="Business Insights", icon="💼")
        _nav_link("pages/7_Customer_Segmentation.py", label="Customer Segmentation", icon="🧩")
        _nav_link("pages/8_Recommendations.py", label="Recommendations", icon="💡")

        st.markdown('<p class="retainai-nav-group">System</p>', unsafe_allow_html=True)
        _nav_link("pages/9_About.py", label="About RetainAI", icon="ℹ️")

        st.markdown(
            """
            <div class="retainai-sidebar-status">
                <span class="retainai-status-dot"></span>
                <b>Model Online</b> · Gradient Boosting
            </div>
            """,
            unsafe_allow_html=True,
        )


def apply_theme() -> None:
    """Inject RetainAI global CSS and render the top-branded sidebar."""
    st.markdown(_GLOBAL_CSS, unsafe_allow_html=True)
    _render_sidebar()


def render_hero(title: str, subtitle: str, badge: str = "RetainAI Platform") -> None:
    """Render a cohesive gradient hero header."""
    st.markdown(
        f"""
        <div class="retainai-hero">
            <span class="retainai-badge">{badge}</span>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(label: str) -> None:
    """Render a crisp uppercase section header."""
    st.markdown(f'<div class="retainai-section-title">{label}</div>', unsafe_allow_html=True)


def render_card(icon: str, title: str, body: str) -> None:
    """Render a styled feature/summary card."""
    st.markdown(
        f"""
        <div class="retainai-card">
            <div class="card-icon">{icon}</div>
            <h4>{title}</h4>
            <p>{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent dark RetainAI styling to a Plotly figure."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 24, 39, 0.45)",
        font=dict(color=TEXT, size=12),
        height=height,
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis=dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.18)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.18)"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
    )
    return fig


def make_risk_gauge(probability: float) -> go.Figure:
    """Build a crisp Plotly gauge chart for single-customer churn risk."""
    pct = probability * 100
    bar_color = DANGER if probability >= 0.7 else WARNING if probability >= 0.4 else SUCCESS
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 36, "color": TEXT}},
            title={"text": "Churn Risk Score", "font": {"size": 14, "color": MUTED}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": MUTED, "tickfont": {"color": MUTED}},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "rgba(17, 24, 39, 0.6)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.2)",
                "steps": [
                    {"range": [0, 40], "color": "rgba(16, 185, 129, 0.16)"},
                    {"range": [40, 70], "color": "rgba(245, 158, 11, 0.16)"},
                    {"range": [70, 100], "color": "rgba(239, 68, 68, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": TEXT, "width": 2},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT),
        height=260,
        margin=dict(l=20, r=20, t=40, b=10),
    )
    return fig
