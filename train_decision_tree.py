
import pandas as pd
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    accuracy_score
)


# 1. Load datasets

print("Loading datasets...")

train_df = pd.read_csv("data/processed/train.csv")
validation_df = pd.read_csv("data/processed/validation.csv")

print("Training data:", train_df.shape)
print("Validation data:", validation_df.shape)


# 2. Separate features and target

X_train = train_df.drop("isFraud", axis=1)
y_train = train_df["isFraud"]

X_validation = validation_df.drop("isFraud", axis=1)
y_validation = validation_df["isFraud"]


# 3. Identify feature types

numerical_features = [
    "step",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

categorical_features = ["type"]


# 4. Preprocess categorical data

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)


# 5. Create Decision Tree pipeline

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            DecisionTreeClassifier(
                max_depth=12,
                min_samples_leaf=100,
                class_weight="balanced",
                random_state=42
            )
        )
    ]
)


# 6. Train the model

print("\nStarting Decision Tree training...")

model.fit(X_train, y_train)

print("\nTraining completed!")


# 7. Predict validation data

print("\nEvaluating on validation data...")

y_pred = model.predict(X_validation)
y_prob = model.predict_proba(X_validation)[:, 1]


# 8. Evaluate model

print("\n" + "=" * 50)
print("DECISION TREE RESULTS")
print("=" * 50)

print("\nClassification Report:")

print(
    classification_report(
        y_validation,
        y_pred,
        target_names=["Legitimate", "Fraud"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_validation, y_pred))

precision = precision_score(
    y_validation, y_pred, zero_division=0
)

recall = recall_score(
    y_validation, y_pred, zero_division=0
)

f1 = f1_score(
    y_validation, y_pred, zero_division=0
)

pr_auc = average_precision_score(
    y_validation, y_prob
)

accuracy = accuracy_score(
    y_validation, y_pred
)

print("\nAdditional Metrics:")
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("PR-AUC:", pr_auc)
print("Accuracy:", accuracy)


# 9. Save trained model

Path("models").mkdir(exist_ok=True)

joblib.dump(
    model,
    "models/decision_tree_model.pkl"
)

print("\nModel saved successfully!")
print("Location: models/decision_tree_model.pkl")


# 10. Save comparison results

comparison_file = Path("reports/model_comparison.csv")

new_result = pd.DataFrame([{
    "Model": "Decision Tree",
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "PR_AUC": pr_auc,
    "Accuracy": accuracy
}])

if comparison_file.exists():
    comparison = pd.read_csv(comparison_file)
    comparison = pd.concat(
        [comparison, new_result],
        ignore_index=True
    )
else:
    comparison = new_result

comparison.to_csv(comparison_file, index=False)

print("\nModel comparison file updated!")
