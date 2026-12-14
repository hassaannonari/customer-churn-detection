# Customer Churn Prediction & Explainability System

End-to-end Machine Learning system that predicts telecommunications customer churn (**0.8461 Test ROC-AUC**, **80% Recall**) and explains individual risk drivers using **SHAP**.

## Architecture & Pipeline
- **Data Cleaning & Feature Engineering (`src/preprocess.py`):** Leak-free `ColumnTransformer` pipeline with `StandardScaler`, `OneHotEncoder`, and domain-engineered features (`TotalServices`, `ChargeRatio`, `IsNewCustomer`).
- **Model Benchmarking (`src/train.py`):** Stratified 80/20 evaluation comparing Logistic Regression (`0.8461` ROC-AUC), Random Forest (`0.8459`), and XGBoost (`0.8428`) with class-imbalance weighting.
- **Explainable AI (`src/explain.py`):** Per-customer SHAP feature attribution identifying top retention anchors and churn triggers.
- **Inference API (`src/api.py`):** FastAPI REST service (`/predict`, `/health`) with Pydantic input validation.
- **Interactive Dashboard (`app.py`):** Streamlit application for real-time churn simulation and SHAP driver visualization.

## Local Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.train
.venv/bin/python -m streamlit run app.py

https://customerchurndetect.streamlit.app/
