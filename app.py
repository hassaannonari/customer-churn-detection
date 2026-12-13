
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="ChurnGuard | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }

    .block-container {
        padding-top: 2rem;
    }

    div[data-testid="stMetric"] {
        background-color: #1c2333;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #30394b;
    }

    .main-title {
        font-size: 35px;
        font-weight: 700;
        color: #ffffff;
    }

    .subtitle {
        color: #9ca3af;
        font-size: 15px;
    }
</style>
""", unsafe_allow_html=True)


# Sidebar
st.sidebar.title("🛡️ ChurnGuard")
st.sidebar.caption("Customer Churn Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Predict Churn",
        "Batch Prediction",
        "Model Performance",
        "Explainability"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Machine Learning Project")
st.sidebar.caption("Version 1.0")


# Dashboard
if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Customer Intelligence Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Monitor customer churn and understand customer behavior.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    # Metrics (dataset/model values will be connected later)
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", "Not loaded")
    col2.metric("Churn Rate", "Not calculated")
    col3.metric("Model Accuracy", "Not evaluated")
    col4.metric("Predictions", "0")

    st.divider()

    st.subheader("Welcome to ChurnGuard")

    st.write(
        """
        ChurnGuard is a machine learning application designed to
        predict customer churn using customer information.

        The system will help businesses:

        - Identify customers likely to leave.
        - Understand customer churn patterns.
        - Analyze customer behavior.
        - Make data-driven retention decisions.
        """
    )

    st.info(
        "The machine learning model and customer analytics "
        "will be connected in upcoming development steps."
    )


# Prediction page
elif page == "Predict Churn":

    st.title("🔍 Predict Customer Churn")

    st.write(
        "This page will accept customer information and "
        "predict whether the customer is likely to churn."
    )

    st.info("Prediction functionality will be implemented after model training.")


# Batch prediction
elif page == "Batch Prediction":

    st.title("📁 Batch Customer Prediction")

    st.write("Upload a CSV containing multiple customer records.")

    st.info("CSV processing will be implemented in a later step.")


# Model performance
elif page == "Model Performance":

    st.title("📈 Model Performance")

    st.write(
        "This page will display model evaluation metrics, "
        "confusion matrix and ROC curve."
    )

    st.info("Evaluation reports will be connected later.")


# Explainability
elif page == "Explainability":

    st.title("🧠 Model Explainability")

    st.write(
        "Understand which customer attributes influence "
        "churn predictions."
    )

    st.info("Feature importance and SHAP will be implemented later.")
