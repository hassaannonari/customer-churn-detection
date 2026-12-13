import joblib
import numpy as np
import pandas as pd
import shap

from src.preprocess import engineer_features, prepare_datasets


def get_feature_names(preprocessor) -> list[str]:
    """Extracts clean human-readable feature names after OneHotEncoding."""
    raw_names = preprocessor.get_feature_names_out()
    # Strip 'num__' and 'cat__' prefixes added by ColumnTransformer
    return [name.split("__", 1)[-1] for name in raw_names]


def explain_customer(customer_df: pd.DataFrame, model_path: str = "models/churn_pipeline.joblib", csv_path: str = "data/telco_churn.csv"):
    """Computes churn probability and top SHAP drivers for a single customer row."""
    pipeline = joblib.load(model_path)
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    # Transform the target customer row
    engineered_df = engineer_features(customer_df)
    X_transformed = preprocessor.transform(engineered_df)
    feature_names = get_feature_names(preprocessor)

    # Background dataset needed by LinearExplainer to compute baseline expectation
    X_train, _, _, _, _ = prepare_datasets(csv_path)
    X_bg = preprocessor.transform(X_train.sample(200, random_state=42))

    explainer = shap.LinearExplainer(classifier, X_bg)
    shap_vals = explainer.shap_values(X_transformed)[0]

    # Pair each feature name with its SHAP impact and sort by largest absolute effect
    contributions = pd.DataFrame({
        "Feature": feature_names,
        "SHAP_Impact": shap_vals,
        "Abs_Impact": np.abs(shap_vals),
    }).sort_values(by="Abs_Impact", ascending=False)

    prob = pipeline.predict_proba(engineered_df)[0, 1]
    return prob, contributions[["Feature", "SHAP_Impact"]].head(5)


if __name__ == "__main__":
    # Test explainability on the first high-risk customer in the test set
    _, X_test, _, y_test, _ = prepare_datasets("data/telco_churn.csv")
    sample_customer = X_test.iloc[[0]]

    prob, top_drivers = explain_customer(sample_customer)
    print(f"Predicted Churn Probability: {prob:.1%} (Actual Churn: {bool(y_test.iloc[0])})")
    print("\nTop 5 Factors Driving This Prediction (+ increases risk, - lowers risk):")
    print(top_drivers.to_string(index=False))