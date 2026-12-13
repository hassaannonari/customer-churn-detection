
from src.preprocessing import (
    load_dataset,
    clean_dataset,
    split_features_target,
    build_preprocessor
)

# Load original dataset
df = load_dataset(
    "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Clean dataset
df = clean_dataset(df)

# Separate features and target
X, y = split_features_target(df)

# Build preprocessing pipeline
preprocessor = build_preprocessor(X)

# Fit and transform features for testing
X_processed = preprocessor.fit_transform(X)

print("Original dataset shape:", df.shape)
print("Features shape:", X.shape)
print("Target shape:", y.shape)
print("Processed features shape:", X_processed.shape)

print("\nMissing values:")
print(X.isnull().sum().sum())

print("\nPreprocessing completed successfully!")
