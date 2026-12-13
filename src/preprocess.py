import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

#Sanitizing and loading the data
def load_and_clean_data(csv_path: str) -> pd.DataFrame:
    """Loads raw Telco CSV, fixes TotalCharges spaces, and drops customerID."""
    df = pd.read_csv(csv_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
    return df

#Feature engineering
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Creates domain features: service count, charge ratio, and new-customer flag."""
    df = df.copy()

    # 1. Activity / Engagement count: how many add-on services the user subscribes to
    service_cols = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    df["TotalServices"] = (df[service_cols] == "Yes").sum(axis=1)

    # 2. Price shock ratio: current monthly bill vs historical monthly average
    avg_spend = df["TotalCharges"] / (df["tenure"] + 1)
    df["ChargeRatio"] = df["MonthlyCharges"] / (avg_spend + 1e-5)

    # 3. Early-tenure risk flag (from our EDA histogram spike)
    df["IsNewCustomer"] = (df["tenure"] <= 6).astype(int)

    return df

#Building the ColumnTransformer
def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Builds a Scikit-Learn ColumnTransformer to scale numbers and encode text."""
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat_cols),
        ]
    )

#Master Entry points
def prepare_datasets(csv_path: str):
    """Runs cleaning, feature engineering, stratified split, and returns X/y sets."""
    df = load_and_clean_data(csv_path)
    df = engineer_features(df)

    X = df.drop(columns=["Churn"])
    y = (df["Churn"] == "Yes").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    preprocessor = build_preprocessor(X_train)
    return X_train, X_test, y_train, y_test, preprocessor
    