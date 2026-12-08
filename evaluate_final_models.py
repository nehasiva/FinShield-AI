
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("Loading test dataset...")

test_df = pd.read_csv("data/processed/test.csv")

print("Test dataset shape:", test_df.shape)

# ==========================================
# 1. XGBOOST CLASSIFICATION - FRAUD DETECTION
# ==========================================

print("\nLoading XGBoost classification model...")

classifier = joblib.load("models/xgboost_model.pkl")

classification_features = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest"
]

X_test_classification = test_df[classification_features]
y_test_classification = test_df["isFraud"]

print("\nEvaluating fraud detection...")

y_pred_classification = classifier.predict(X_test_classification)
y_prob_classification = classifier.predict_proba(
    X_test_classification
)[:, 1]

accuracy = accuracy_score(
    y_test_classification,
    y_pred_classification
)

precision = precision_score(
    y_test_classification,
    y_pred_classification,
    zero_division=0
)

recall = recall_score(
    y_test_classification,
    y_pred_classification,
    zero_division=0
)

f1 = f1_score(
    y_test_classification,
    y_pred_classification,
    zero_division=0
)

pr_auc = average_precision_score(
    y_test_classification,
    y_prob_classification
)

cm = confusion_matrix(
    y_test_classification,
    y_pred_classification
)

print("\n" + "=" * 50)
print("XGBOOST CLASSIFICATION - TEST RESULTS")
print("=" * 50)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
print("PR-AUC:", pr_auc)

print("\nConfusion Matrix:")
print(cm)

# ==========================================
# 2. XGBOOST REGRESSION - AMOUNT PREDICTION
# ==========================================

print("\nLoading XGBoost regression model...")

regressor = joblib.load(
    "models/xgboost_regressor_model.pkl"
)

regression_features = [
    "step",
    "type",
    "oldbalanceOrg",
    "oldbalanceDest"
]

X_test_regression = test_df[regression_features]
y_test_regression = test_df["amount"]

print("\nEvaluating transaction amount prediction...")

y_pred_regression = regressor.predict(X_test_regression)
y_pred_regression = np.maximum(y_pred_regression, 0)

mae = mean_absolute_error(
    y_test_regression,
    y_pred_regression
)

rmse = np.sqrt(
    mean_squared_error(
        y_test_regression,
        y_pred_regression
    )
)

r2 = r2_score(
    y_test_regression,
    y_pred_regression
)

print("\n" + "=" * 50)
print("XGBOOST REGRESSION - TEST RESULTS")
print("=" * 50)

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

# ==========================================
# 3. SAVE FINAL RESULTS
# ==========================================

Path("reports").mkdir(exist_ok=True)

results = pd.DataFrame([
    {
        "Task": "Fraud Classification",
        "Model": "XGBoost Classifier",
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "PR_AUC": pr_auc,
        "MAE": np.nan,
        "RMSE": np.nan,
        "R2_Score": np.nan
    },
    {
        "Task": "Amount Regression",
        "Model": "XGBoost Regressor",
        "Accuracy": np.nan,
        "Precision": np.nan,
        "Recall": np.nan,
        "F1_Score": np.nan,
        "PR_AUC": np.nan,
        "MAE": mae,
        "RMSE": rmse,
        "R2_Score": r2
    }
])

results.to_csv(
    "reports/final_test_results.csv",
    index=False
)

print("\nFinal test results saved!")
print("Location: reports/final_test_results.csv")
