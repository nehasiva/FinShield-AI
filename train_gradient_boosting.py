
import pandas as pd
import joblib
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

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

# Select a random sample of 500,000 transactions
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

# Give more importance to the minority fraud class
sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), ["type"])
    ],
    remainder="passthrough"
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.1,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=42
        ))
    ]
)

print("\nStarting Histogram-based Gradient Boosting training...")

model.fit(
    X_train,
    y_train,
    classifier__sample_weight=sample_weights
)

print("\nTraining completed!")

print("\nEvaluating on full validation data...")

y_pred = model.predict(X_validation)
y_prob = model.predict_proba(X_validation)[:, 1]

print("\n" + "=" * 50)
print("GRADIENT BOOSTING RESULTS")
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

Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/gradient_boosting_model.pkl")

print("\nModel saved successfully!")
print("Location: models/gradient_boosting_model.pkl")

# Update model comparison CSV
comparison_file = Path("reports/model_comparison.csv")

new_result = pd.DataFrame([{
    "Model": "Gradient Boosting (Histogram)",
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "PR_AUC": pr_auc,
    "Accuracy": accuracy
}])

comparison = pd.read_csv(comparison_file)

# Prevent duplicate entries if the script is run again
comparison = comparison[
    comparison["Model"] != "Gradient Boosting (Histogram)"
]

comparison = pd.concat(
    [comparison, new_result],
    ignore_index=True
)

comparison.to_csv(comparison_file, index=False)

print("\nModel comparison file updated!")
