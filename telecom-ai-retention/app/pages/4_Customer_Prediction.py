import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from loaders import load_model, load_preprocessor
from src.feature_engineering import clean_raw_data, engineer_features
from src.preprocessing import transform
from ui import apply_theme, make_risk_gauge, render_hero, render_section_title

st.set_page_config(page_title="Customer Prediction — RetainAI", page_icon="🔮", layout="wide")
apply_theme()
render_hero(
    title="Live Customer Churn Prediction",
    subtitle=(
        "Score any customer profile in real time using the production model. "
        "Continue to Explain Prediction and Recommendations to inspect SHAP drivers and next best actions."
    ),
    badge="Real-Time Inference",
)

with st.form("customer_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Demographics**")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
        partner = st.selectbox("Has Partner", ["Yes", "No"])
        dependents = st.selectbox("Has Dependents", ["Yes", "No"])

        st.markdown("**Tenure & Billing**")
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 70.0)
        total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, float(tenure * monthly_charges))

    with col2:
        st.markdown("**Contract & Payment**")
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )

        st.markdown("**Phone Service**")
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])

    with col3:
        st.markdown("**Internet & Add-ons**")
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    submitted = st.form_submit_button("Predict Churn Risk", type="primary")

if submitted:
    raw_input = pd.DataFrame([{
        "customerID": "live-input",
        "gender": gender, "SeniorCitizen": senior_citizen, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone_service,
        "MultipleLines": multiple_lines, "InternetService": internet_service,
        "OnlineSecurity": online_security, "OnlineBackup": online_backup,
        "DeviceProtection": device_protection, "TechSupport": tech_support,
        "StreamingTV": streaming_tv, "StreamingMovies": streaming_movies,
        "Contract": contract, "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method, "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges, "Churn": "No",  # placeholder, dropped before scoring
    }])

    preprocessor = load_preprocessor()
    cleaned = clean_raw_data(raw_input)
    engineered = engineer_features(
        cleaned,
        revenue_bin_edges=preprocessor.revenue_bin_edges,
        spend_bin_edges=preprocessor.spend_bin_edges,
        high_value_threshold=preprocessor.high_value_threshold,
    )
    engineered_for_model = engineered.drop(columns=["Churn"])

    X_live = transform(engineered_for_model, preprocessor)

    model = load_model()
    proba = model.predict_proba(X_live)[0, 1]
    prediction = "Churn" if proba >= 0.5 else "No Churn"

    st.markdown("---")
    render_section_title("Prediction Result")

    c1, c2 = st.columns([1.15, 1.85])
    with c1:
        st.plotly_chart(make_risk_gauge(proba), width="stretch", key="pred_risk_gauge")
    with c2:
        m1, m2 = st.columns(2)
        m1.metric("Predicted Probability", f"{proba:.1%}")
        m2.metric("Classification", prediction)
        if proba >= 0.7:
            st.error("🔴 **Urgent risk** — prioritize for immediate retention specialist outreach.")
        elif proba >= 0.4:
            st.warning("🟠 **Elevated risk** — schedule proactive outreach within the week.")
        else:
            st.success("🟢 **Low risk** — no immediate intervention needed; keep in standard engagement.")
        st.info("Saved — open **Explain Prediction** or **Recommendations** in the sidebar to see SHAP drivers and tailored actions.")

    # Store for the Explain Prediction and Recommendations pages
    st.session_state["last_prediction"] = {
        "X_live": X_live,
        "proba": proba,
        "raw_input": raw_input.drop(columns=["customerID", "Churn"]).to_dict(orient="records")[0],
    }
