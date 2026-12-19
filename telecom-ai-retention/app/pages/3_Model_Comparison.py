import sys
from pathlib import Path

import json
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from loaders import load_model, load_model_comparison, load_metrics
from ui import apply_theme, render_hero

st.set_page_config(page_title="Model Comparison — RetainAI", page_icon="🏆", layout="wide")
apply_theme()
render_hero(
    title="Model Benchmark & Comparison",
    subtitle="Side-by-side comparison of 10 classification models across Accuracy, Precision, Recall, F1, and ROC AUC.",
    badge="Evaluation",
)

comparison = load_model_comparison()
metrics = load_metrics()

st.markdown(
    f"**Winner: {comparison['winner']}** — selected by "
    f"*{comparison['winner_selection_criterion']}*."
)
st.info(comparison["note"])

comp_df = pd.DataFrame(comparison["phase4_comparison"]).sort_values("f1_score", ascending=False)

st.subheader("Phase 4: 10-Model Comparison")
fig = px.bar(
    comp_df, x="model", y=["precision", "recall", "f1_score", "roc_auc"],
    barmode="group", labels={"value": "Score", "model": "Model", "variable": "Metric"},
)
fig.update_layout(xaxis_tickangle=-30)
st.plotly_chart(fig, width="stretch", key="mc_comparison_bar")

st.dataframe(
    comp_df.style.format({
        "accuracy": "{:.3f}", "precision": "{:.3f}", "recall": "{:.3f}",
        "f1_score": "{:.3f}", "roc_auc": "{:.3f}",
    }).background_gradient(subset=["f1_score"], cmap="Greens"),
    width="stretch",
)

st.subheader("Phase 5: Hyperparameter Tuning")
st.warning(comparison["phase5_tuning_note"])

st.subheader("Production Model — Live Test-Set Performance")
st.caption(
    "Reproduced by `src/train.py` (may differ slightly from the notebook's "
    "numbers above due to a different train/test split draw — both are "
    "valid; the notebook numbers are the ones referenced throughout this app)."
)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
c2.metric("Precision", f"{metrics['precision']:.3f}")
c3.metric("Recall", f"{metrics['recall']:.3f}")
c4.metric("F1 Score", f"{metrics['f1_score']:.3f}")
c5.metric("ROC AUC", f"{metrics['roc_auc']:.3f}")

cm_path = Path(__file__).resolve().parent.parent.parent / "models" / "confusion_matrix.json"
col_cm, col_fi = st.columns(2)

with col_cm:
    st.markdown("**Confusion Matrix (held-out test set)**")
    if cm_path.exists():
        cm = json.loads(cm_path.read_text())
        labels = ["No Churn", "Churn"]
        cm_fig = px.imshow(
            cm, x=labels, y=labels, text_auto=True, aspect="auto",
            color_continuous_scale="Blues",
            labels={"x": "Predicted", "y": "Actual", "color": "Customers"},
        )
        st.plotly_chart(cm_fig, width="stretch", key="mc_confusion_matrix")
    else:
        st.info("Confusion matrix not available. Run `python -m src.train` to generate it.")

with col_fi:
    st.markdown("**Top 15 Feature Importances**")
    model = load_model()
    if hasattr(model, "feature_importances_") and hasattr(model, "feature_names_in_"):
        fi = (
            pd.Series(model.feature_importances_, index=model.feature_names_in_)
            .sort_values(ascending=False).head(15).iloc[::-1]
        )
        fi_fig = px.bar(fi, orientation="h", labels={"value": "Importance", "index": "Feature"})
        fi_fig.update_layout(showlegend=False)
        st.plotly_chart(fi_fig, width="stretch", key="mc_feature_importance")
