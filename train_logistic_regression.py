
import pandas as pd
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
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


# 3. Identify numerical and categorical columns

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
        ("num", StandardScaler(), numerical_features),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    sparse_threshold=1.0
)


# 5. Create Logistic Regression pipeline

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                solver="saga",
                max_iter=100,
                tol=0.001,
                random_state=42
            )
        )
    ]
)


# 6. Train the model

print("\nStarting Logistic Regression training...")

model.fit(X_train, y_train)

print("\nTraining completed!")


# 7. Predict on validation dataset

print("\nEvaluating on validation data...")

y_pred = model.predict(X_validation)
y_prob = model.predict_proba(X_validation)[:, 1]


# 8. Evaluation

print("\n" + "=" * 50)
print("LOGISTIC REGRESSION RESULTS")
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

print("\nAdditional Metrics:")

print("Precision:", precision_score(
    y_validation, y_pred, zero_division=0
))

print("Recall:", recall_score(
    y_validation, y_pred, zero_division=0
))

print("F1 Score:", f1_score(
    y_validation, y_pred, zero_division=0
))

print("PR-AUC:", average_precision_score(
    y_validation, y_prob
))


# 9. Save trained model

Path("models").mkdir(exist_ok=True)

joblib.dump(
    model,
    "models/logistic_regression_model.pkl"
)

print("\nModel saved successfully!")
print("Location: models/logistic_regression_model.pkl")
