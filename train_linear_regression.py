
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("Loading datasets...")

train_df = pd.read_csv("data/processed/train.csv")
validation_df = pd.read_csv("data/processed/validation.csv")

print("Training data:", train_df.shape)
print("Validation data:", validation_df.shape)

# Select input features and target
features = [
    "step",
    "type",
    "oldbalanceOrg",
    "oldbalanceDest"
]

X_train = train_df[features]
y_train = train_df["amount"]

X_validation = validation_df[features]
y_validation = validation_df["amount"]

# Preprocess numerical and categorical features
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), [
            "step",
            "oldbalanceOrg",
            "oldbalanceDest"
        ]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["type"])
    ]
)

# Build Linear Regression pipeline
regression_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ]
)

# Transform the skewed target using log1p
model = TransformedTargetRegressor(
    regressor=regression_pipeline,
    func=np.log1p,
    inverse_func=np.expm1
)

print("\nStarting Linear Regression training...")

model.fit(X_train, y_train)

print("\nTraining completed!")

print("\nPredicting transaction amounts...")

y_pred = model.predict(X_validation)

# Prevent negative predicted transaction amounts
y_pred = np.maximum(y_pred, 0)

# Calculate regression metrics
mae = mean_absolute_error(y_validation, y_pred)
rmse = np.sqrt(mean_squared_error(y_validation, y_pred))
r2 = r2_score(y_validation, y_pred)

print("\n" + "=" * 50)
print("LINEAR REGRESSION RESULTS")
print("=" * 50)

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Save trained model
Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/linear_regression_model.pkl")

print("\nModel saved successfully!")
print("Location: models/linear_regression_model.pkl")

# Update regression comparison file
comparison_file = Path("reports/regression_model_comparison.csv")

new_result = pd.DataFrame([{
    "Model": "Linear Regression",
    "MAE": mae,
    "RMSE": rmse,
    "R2_Score": r2
}])

if comparison_file.exists():
    comparison = pd.read_csv(comparison_file)
    comparison = comparison[
        comparison["Model"] != "Linear Regression"
    ]
    comparison = pd.concat(
        [comparison, new_result],
        ignore_index=True
    )
else:
    comparison = new_result

comparison.to_csv(comparison_file, index=False)

print("\nRegression comparison file updated!")
