
import pandas as pd
import joblib
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    accuracy_score
)

print("Loading datasets...")

train_df = pd.read_csv("data/processed/train.csv")
validation_df = pd.read_csv("data/processed/validation.csv")

print("Original training data:", train_df.shape)

# Take a random sample of 500,000 transactions
train_sample = train_df.sample(
    n=500000,
    random_state=42
)

print("Sampled training data:", train_sample.shape)
print("Validation data:", validation_df.shape)

X_train = train_sample.drop("isFraud", axis=1)
y_train = train_sample["isFraud"]

X_validation = validation_df.drop("isFraud", axis=1)
y_validation = validation_df["isFraud"]

# Calculate class imbalance ratio
fraud_count = (y_train == 1).sum()
legitimate_count = (y_train == 0).sum()

scale_pos_weight = legitimate_count / fraud_count

print("\nFraud transactions in sample:", fraud_count)
print("Legitimate transactions in sample:", legitimate_count)
print("Class weight:", scale_pos_weight)

# Encode transaction type
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(
            handle_unknown="ignore"
        ), ["type"])
    ],
    remainder="passthrough"
)

# Build XGBoost model
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42
        ))
    ]
)

print("\nStarting XGBoost training...")

model.fit(X_train, y_train)

print("\nTraining completed!")

print("\nEvaluating on full validation data...")

y_pred = model.predict(X_validation)
y_prob = model.predict_proba(X_validation)[:, 1]

print("\n" + "=" * 50)
print("XGBOOST RESULTS")
print("=" * 50)

print("\nClassification Report:")

print(classification_report(
    y_validation,
    y_pred,
    target_names=["Legitimate", "Fraud"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_validation, y_pred))

precision = precision_score(y_validation, y_pred, zero_division=0)
recall = recall_score(y_validation, y_pred, zero_division=0)
f1 = f1_score(y_validation, y_pred, zero_division=0)
pr_auc = average_precision_score(y_validation, y_prob)
accuracy = accuracy_score(y_validation, y_pred)

print("\nAdditional Metrics:")
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("PR-AUC:", pr_auc)
print("Accuracy:", accuracy)

# Save trained model
Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/xgboost_model.pkl")

print("\nModel saved successfully!")
print("Location: models/xgboost_model.pkl")

# Update comparison file
comparison_file = Path("reports/model_comparison.csv")

new_result = pd.DataFrame([{
    "Model": "XGBoost (500k sample)",
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "PR_AUC": pr_auc,
    "Accuracy": accuracy
}])

comparison = pd.read_csv(comparison_file)

# Avoid duplicate entries
comparison = comparison[
    comparison["Model"] != "XGBoost (500k sample)"
]

comparison = pd.concat(
    [comparison, new_result],
    ignore_index=True
)

comparison.to_csv(comparison_file, index=False)

print("\nModel comparison file updated!")
