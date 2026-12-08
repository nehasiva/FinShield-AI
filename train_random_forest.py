
import pandas as pd
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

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


# 4. Preprocessing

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


# 5. Create Random Forest pipeline

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=15,
                min_samples_leaf=50,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42
            )
        )
    ]
)


# 6. Train model

print("\nStarting Random Forest training...")

model.fit(X_train, y_train)

print("\nTraining completed!")


# 7. Validation predictions

print("\nEvaluating on validation data...")

y_pred = model.predict(X_validation)
y_prob = model.predict_proba(X_validation)[:, 1]


# 8. Evaluation

print("\n" + "=" * 50)
print("RANDOM FOREST RESULTS")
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


# 9. Save model

Path("models").mkdir(exist_ok=True)

joblib.dump(
    model,
    "models/random_forest_model.pkl"
)

print("\nModel saved successfully!")
print("Location: models/random_forest_model.pkl")


# 10. Update model comparison CSV

comparison_file = Path("reports/model_comparison.csv")

new_result = pd.DataFrame([{
    "Model": "Random Forest",
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "PR_AUC": pr_auc,
    "Accuracy": accuracy
}])

comparison = pd.read_csv(comparison_file)

comparison = pd.concat(
    [comparison, new_result],
    ignore_index=True
)

comparison.to_csv(comparison_file, index=False)

print("\nModel comparison file updated!")
