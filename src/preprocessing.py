
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer


def load_dataset(file_path):
    """
    Load the raw customer churn dataset.
    """

    df = pd.read_csv(file_path)

    return df


def clean_dataset(df):
    """
    Clean the Telco Customer Churn dataset.
    """

    df = df.copy()

    # Remove duplicate records
    df = df.drop_duplicates()

    # Remove customer ID because it is an identifier,
    # not a useful predictive feature.
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Convert TotalCharges into numeric values.
    # Invalid or blank values become NaN.
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"],
            errors="coerce"
        )

    return df


def split_features_target(df, target_column="Churn"):
    """
    Separate input features and target variable.
    """

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    X = df.drop(columns=[target_column])
    y = df[target_column]

    return X, y


def build_preprocessor(X):
    """
    Build reusable numerical and categorical preprocessing.
    """

    # Identify numerical columns
    numerical_columns = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    # Identify categorical columns
    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Numerical preprocessing
    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    # Categorical preprocessing
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    # Combine both pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_columns
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        ]
    )

    return preprocessor
