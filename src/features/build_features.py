
import pandas as pd


def create_tenure_group(df):
    """
    Categorize customers based on their tenure.
    """

    df = df.copy()

    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=[
            "New",
            "Growing",
            "Established",
            "Loyal"
        ]
    )

    return df


def create_service_count(df):
    """
    Count the number of additional services
    used by each customer.
    """

    df = df.copy()

    service_columns = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    available_columns = [
        column
        for column in service_columns
        if column in df.columns
    ]

    df["num_services"] = (
        df[available_columns]
        .eq("Yes")
        .sum(axis=1)
    )

    return df


def build_features(df):
    """
    Apply all feature engineering operations.
    """

    df = create_tenure_group(df)

    df = create_service_count(df)

    return df
