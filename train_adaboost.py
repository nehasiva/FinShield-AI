
import pandas as pd
import joblib
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import AdaBoostClassifier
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

print("Loading datasets...")

train_df = pd.read_csv("data/processed/train.csv")
validation_df = pd.read_csv("data/processed/validation.csv")

print("Training data:", train_df.shape)
print("Validation data:", validation_df.shape)

X_train = train_df.drop("isFraud", axis=1)
y_train = train_df["isFraud"]

X_validation = validation_df.drop("isFraud", axis=1)
y_validation = validation_df["isFraud"]

categorical_features = ["type"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ],
    remainder="passthrough"
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", AdaBoostClassifier(
            estimator=DecisionTreeClassifier(
                max_depth=2,
                min_samples_leaf=50,
                class_weight="balanced",
                random_state=42
            ),
            n_estimators=100,
            learning_rate=0.5,
            random_state=42
        ))
    ]
)

print("\nStarting AdaBoost training...")

model.fit(X_train, y_train)

print("\nTraining completed!")

print("\nEvaluating on validation data...")

y_pred = model.predict(X_validation)
y_prob = model.predict_proba(X_validation)[:, 1]

print("\n" + "=" * 50)
print("ADABOOST RESULTS")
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

joblib.dump(model, "models/adaboost_model.pkl")

print("\nModel saved successfully!")
print("Location: models/adaboost_model.pkl")

comparison_file = Path("reports/model_comparison.csv")

new_result = pd.DataFrame([{
    "Model": "AdaBoost",
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "PR_AUC": pr_auc,
    "Accuracy": accuracy
}])

comparison = pd.read_csv(comparison_file)
comparison = pd.concat([comparison, new_result], ignore_index=True)
comparison.to_csv(comparison_file, index=False)

print("\nModel comparison file updated!")
