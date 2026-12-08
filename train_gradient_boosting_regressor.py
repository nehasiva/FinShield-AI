
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("Loading datasets...")

train_df = pd.read_csv("data/processed/train.csv")
validation_df = pd.read_csv("data/processed/validation.csv")

print("Original training data:", train_df.shape)

# Use the same sample size as previous models
train_sample = train_df.sample(
    n=500000,
    random_state=42
)

print("Sampled training data:", train_sample.shape)
print("Validation data:", validation_df.shape)

features = [
    "step",
    "type",
    "oldbalanceOrg",
    "oldbalanceDest"
]

X_train = train_sample[features]
y_train = train_sample["amount"]

X_validation = validation_df[features]
y_validation = validation_df["amount"]

# Encode transaction type
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["type"])
    ],
    remainder="passthrough"
)

# Gradient Boosting pipeline
regression_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            min_samples_leaf=100,
            loss="squared_error",
            random_state=42
        ))
    ]
)

# Log transformation of target
model = TransformedTargetRegressor(
    regressor=regression_pipeline,
    func=np.log1p,
    inverse_func=np.expm1
)

print("\nStarting Gradient Boosting Regression training...")

model.fit(X_train, y_train)

print("\nTraining completed!")

print("\nPredicting transaction amounts...")

y_pred = model.predict(X_validation)
y_pred = np.maximum(y_pred, 0)

# Evaluation metrics
mae = mean_absolute_error(y_validation, y_pred)
rmse = np.sqrt(mean_squared_error(y_validation, y_pred))
r2 = r2_score(y_validation, y_pred)

print("\n" + "=" * 50)
print("GRADIENT BOOSTING REGRESSION RESULTS")
print("=" * 50)

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Save model
Path("models").mkdir(exist_ok=True)

joblib.dump(
    model,
    "models/gradient_boosting_regressor_model.pkl"
)

print("\nModel saved successfully!")
print("Location: models/gradient_boosting_regressor_model.pkl")

# Update comparison file
comparison_file = Path("reports/regression_model_comparison.csv")

new_result = pd.DataFrame([{
    "Model": "Gradient Boosting Regressor (500k sample)",
    "MAE": mae,
    "RMSE": rmse,
    "R2_Score": r2
}])

if comparison_file.exists():
    comparison = pd.read_csv(comparison_file)
    comparison = comparison[
        comparison["Model"] != "Gradient Boosting Regressor (500k sample)"
    ]
    comparison = pd.concat(
        [comparison, new_result],
        ignore_index=True
    )
else:
    comparison = new_result

comparison.to_csv(comparison_file, index=False)

print("\nRegression comparison file updated!")
