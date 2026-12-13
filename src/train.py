import os
import joblib
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
from xgboost import XGBClassifier

from src.preprocess import prepare_datasets


def train_and_evaluate(csv_path: str = "data/telco_churn.csv", model_dir: str = "models"):
    # 1. Load stratified train/test splits and unfitted ColumnTransformer
    X_train, X_test, y_train, y_test, preprocessor = prepare_datasets(csv_path)

    # Calculate class imbalance ratio for XGBoost (negatives / positives)
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_weight = neg_count / pos_count

    # 2. Define candidate models
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, class_weight="balanced", random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_weight,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    best_model_name = None
    best_pipeline = None
    best_auc = 0.0

    print(f"{'Model':<22} | {'ROC-AUC':<8} | {'Recall':<8} | {'Precision':<9} | {'F1':<8}")
    print("-" * 68)

    # 3. Train, evaluate, and compare every model on unseen X_test
    for name, classifier in models.items():
        # clone() ensures each model gets its own fresh, unfitted copy of preprocessor
        pipeline = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("classifier", classifier),
            ]
        )

        pipeline.fit(X_train, y_train)

        # Predicted probabilities for class 1 (Churn = Yes) and binary labels
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        y_pred = pipeline.predict(X_test)

        auc = roc_auc_score(y_test, y_prob)
        rec = recall_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print(f"{name:<22} | {auc:<8.4f} | {rec:<8.4f} | {prec:<9.4f} | {f1:<8.4f}")

        if auc > best_auc:
            best_auc = auc
            best_model_name = name
            best_pipeline = pipeline

    # 4. Save the winning end-to-end pipeline artifact
    os.makedirs(model_dir, exist_ok=True)
    save_path = os.path.join(model_dir, "churn_pipeline.joblib")
    joblib.dump(best_pipeline, save_path, compress=3)

    print("\n" + "=" * 68)
    print(f"Winner: {best_model_name} (Test ROC-AUC: {best_auc:.4f})")
    print(f"Saved pipeline artifact to: {save_path}")
    print("\nDetailed Classification Report (Winner):")
    print(classification_report(y_test, best_pipeline.predict(X_test), target_names=["Stayed", "Churned"]))


if __name__ == "__main__":
    train_and_evaluate()