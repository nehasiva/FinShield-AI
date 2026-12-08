# FinShield AI – Smart Financial Fraud Detection System

## Project Overview

FinShield AI is a machine learning-based system designed to detect potentially fraudulent financial transactions and estimate transaction amounts.

The project uses the PaySim synthetic mobile money transaction dataset. It includes two machine learning tasks:

1. **Fraud Detection:** Classifies transactions as fraudulent or legitimate.
2. **Transaction Amount Estimation:** Predicts an analytical estimate of the transaction amount using transaction-related features.

A Gradio web application allows users to enter transaction details and view predictions.

## Objectives

- Identify potentially fraudulent financial transactions.
- Handle highly imbalanced transaction data.
- Compare multiple machine learning algorithms.
- Evaluate models using suitable performance metrics.
- Build an interactive application for predictions.

## Dataset

**Dataset:** PaySim – Synthetic Financial Dataset for Mobile Money

The original dataset contains approximately 6.36 million transactions.

Target variables:
- `isFraud`: Indicates whether a transaction is fraudulent.
- `amount`: Transaction amount used as the regression target.

The dataset contains a highly imbalanced fraud distribution, with approximately 0.129% fraudulent transactions.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Imbalanced-learn
- Joblib
- Gradio

## Machine Learning Models

### Fraud Classification
- Logistic Regression
- Decision Tree
- Random Forest
- AdaBoost
- Histogram Gradient Boosting
- XGBoost Classifier

### Transaction Amount Regression
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor

## Final Model Performance

### XGBoost Classifier – Fraud Detection

| Metric | Test Result |
|---|---:|
| Accuracy | 98.86% |
| Precision | 55.48% |
| Recall | 92.65% |
| F1-Score | 69.40% |
| PR-AUC | 90.41% |

The classifier detected 1,160 out of 1,252 fraudulent transactions in the held-out test dataset.

### XGBoost Regressor – Amount Estimation

| Metric | Test Result |
|---|---:|
| MAE | 109,470.93 |
| RMSE | 389,263.99 |
| R² Score | 0.4990 |

The regression model explains approximately 49.90% of the variation in transaction amounts on the test dataset.

## Application Screenshots

### FinShield AI Interface

![FinShield AI Home](screenshots/finshield_home.png)

### Transaction Prediction

![FinShield AI Prediction](screenshots/finshield_prediction.png)

## How to Run the Project

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd FinShield-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
python app.py
```

Open the local Gradio URL displayed in the terminal.

## Important Notes

- The dataset is highly imbalanced, so accuracy alone does not represent fraud detection performance.
- The test results are based on a chronological held-out test dataset.
- Fraud probability is a model estimate, not a guarantee that a transaction is fraudulent.
- Transaction amount prediction is an analytical estimate and should not replace the actual transaction amount.

## Project Status

Completed – Model training, evaluation, and Gradio application development.

## Author

Neha Siva