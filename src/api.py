import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI
from pydantic import BaseModel

from src.preprocess import engineer_features, prepare_datasets
from src.explain import get_feature_names

app = FastAPI(title="Telco Customer Churn Prediction API", version="1.0.0")

# Load trained pipeline and initialize SHAP explainer once at startup
pipeline = joblib.load("models/churn_pipeline.joblib")
preprocessor = pipeline.named_steps["preprocessor"]
classifier = pipeline.named_steps["classifier"]
feature_names = get_feature_names(preprocessor)

X_train, _, _, _, _ = prepare_datasets("data/telco_churn.csv")
X_bg = preprocessor.transform(X_train.sample(100, random_state=42))
explainer = shap.LinearExplainer(classifier, X_bg)


class CustomerInput(BaseModel):
    gender: str = "Male"
    SeniorCitizen: int = 0
    Partner: str = "No"
    Dependents: str = "No"
    tenure: int = 12
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "No"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "No"
    StreamingMovies: str = "No"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = 75.0
    TotalCharges: float = 900.0


@app.get("/health")
def health_check():
    return {"status": "healthy", "model": type(classifier).__name__}


@app.post("/predict")
def predict_churn(customer: CustomerInput):
    # 1. Convert validated Pydantic schema into a 1-row DataFrame
    raw_df = pd.DataFrame([customer.model_dump()])
    engineered_df = engineer_features(raw_df)

    # 2. Predict churn probability
    prob = float(pipeline.predict_proba(engineered_df)[0, 1])
    risk_tier = "High" if prob >= 0.65 else ("Medium" if prob >= 0.35 else "Low")

    # 3. Compute top 5 SHAP drivers
    X_trans = preprocessor.transform(engineered_df)
    shap_vals = explainer.shap_values(X_trans)[0]
    drivers = (
        pd.DataFrame({"feature": feature_names, "impact": shap_vals})
        .assign(abs_impact=lambda d: d["impact"].abs())
        .sort_values("abs_impact", ascending=False)
        .head(5)[["feature", "impact"]]
        .to_dict(orient="records")
    )

    return {
        "churn_probability": round(prob, 4),
        "churn_prediction": prob >= 0.50,
        "risk_tier": risk_tier,
        "top_drivers": drivers,
    }