import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src.preprocess import engineer_features, prepare_datasets
from src.explain import get_feature_names

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    pipeline = joblib.load("models/churn_pipeline.joblib")
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = get_feature_names(preprocessor)

    X_train, _, _, _, _ = prepare_datasets("data/telco_churn.csv")
    X_bg = preprocessor.transform(X_train.sample(100, random_state=42))
    explainer = shap.LinearExplainer(classifier, X_bg)
    return pipeline, preprocessor, explainer, feature_names


pipeline, preprocessor, explainer, feature_names = load_artifacts()

st.title("📊 Telco Customer Churn Prediction & Explainability")
st.markdown(
    "Adjust customer account, billing, and service attributes in the sidebar to "
    "predict churn probability and inspect **SHAP feature contributions** in real time."
)

# --- Sidebar Inputs ---
st.sidebar.header("Customer Profile")

contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
tenure = st.sidebar.slider("Tenure (Months)", min_value=0, max_value=72, value=6)
monthly_charges = st.sidebar.slider("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=85.0, step=0.5)
total_charges = st.sidebar.number_input(
    "Total Charges ($)",
    min_value=0.0,
    max_value=10000.0,
    value=float(round(tenure * monthly_charges, 2)),
    step=10.0,
)

st.sidebar.subheader("Services & Billing")
internet_service = st.sidebar.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
online_security = st.sidebar.selectbox("Online Security", ["No", "Yes", "No internet service"])
tech_support = st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"])
online_backup = st.sidebar.selectbox("Online Backup", ["No", "Yes", "No internet service"])
device_protection = st.sidebar.selectbox("Device Protection", ["No", "Yes", "No internet service"])
streaming_tv = st.sidebar.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
streaming_movies = st.sidebar.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

payment_method = st.sidebar.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
)
paperless_billing = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
senior_citizen = st.sidebar.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
partner = st.sidebar.selectbox("Partner", ["No", "Yes"])
dependents = st.sidebar.selectbox("Dependents", ["No", "Yes"])
phone_service = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
multiple_lines = st.sidebar.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])

# Build 1-row DataFrame matching training schema
input_df = pd.DataFrame(
    [
        {
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }
    ]
)

engineered_df = engineer_features(input_df)
churn_prob = float(pipeline.predict_proba(engineered_df)[0, 1])

# --- Main Output Panel ---
col1, col2, col3 = st.columns(3)
col1.metric("Churn Probability", f"{churn_prob:.1%}")

if churn_prob >= 0.65:
    col2.metric("Risk Tier", "🔴 High Risk")
    col3.info("**Action:** Offer immediate 1-year contract discount or priority tech support outreach.")
elif churn_prob >= 0.35:
    col2.metric("Risk Tier", "🟡 Medium Risk")
    col3.info("**Action:** Send targeted loyalty bundle (Online Security / Backup trial).")
else:
    col2.metric("Risk Tier", "🟢 Low Risk")
    col3.success("**Action:** Healthy retention profile — standard engagement.")

st.divider()

# --- SHAP Explainability Section ---
st.subheader("Why Did the Model Make This Prediction? (Top SHAP Drivers)")

X_trans = preprocessor.transform(engineered_df)
shap_vals = explainer.shap_values(X_trans)[0]

shap_df = (
    pd.DataFrame({"Feature": feature_names, "SHAP Impact": shap_vals})
    .assign(AbsImpact=lambda d: d["SHAP Impact"].abs())
    .sort_values("AbsImpact", ascending=False)
    .head(8)
    .sort_values("SHAP Impact", ascending=True)
)

st.bar_chart(shap_df.set_index("Feature")["SHAP Impact"], horizontal=True)
st.caption(
    "Positive bars (+ right) push the customer toward churning; "
    "negative bars (- left) anchor the customer toward staying."
)