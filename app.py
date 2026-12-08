
import gradio as gr
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# =====================================
# LOAD TRAINED MODELS
# =====================================

print("Loading FinShield AI models...")

classifier = joblib.load(
    "models/xgboost_model.pkl"
)

regressor = joblib.load(
    "models/xgboost_regressor_model.pkl"
)

print("Models loaded successfully!")


# =====================================
# FRAUD DETECTION FUNCTION
# =====================================

def predict_transaction(
    step,
    transaction_type,
    amount,
    oldbalanceOrg,
    oldbalanceDest
):

    # Classification input
    classification_input = pd.DataFrame([{
        "step": step,
        "type": transaction_type,
        "amount": amount,
        "oldbalanceOrg": oldbalanceOrg,
        "oldbalanceDest": oldbalanceDest
    }])

    # Predict fraud
    fraud_prediction = classifier.predict(
        classification_input
    )[0]

    fraud_probability = classifier.predict_proba(
        classification_input
    )[0][1]

    if fraud_prediction == 1:
        fraud_result = "FRAUDULENT TRANSACTION"
    else:
        fraud_result = "LEGITIMATE TRANSACTION"

    # =================================
    # AMOUNT REGRESSION
    # =================================

    regression_input = pd.DataFrame([{
        "step": step,
        "type": transaction_type,
        "oldbalanceOrg": oldbalanceOrg,
        "oldbalanceDest": oldbalanceDest
    }])

    estimated_amount = regressor.predict(
        regression_input
    )[0]

    estimated_amount = max(0, estimated_amount)

    # =================================
    # RETURN RESULTS
    # =================================

    return (
        fraud_result,
        f"{fraud_probability * 100:.2f}%",
        f"{estimated_amount:,.2f}"
    )


# =====================================
# GRADIO INTERFACE
# =====================================

with gr.Blocks(title="FinShield AI") as app:

    gr.Markdown(
        """
        # FinShield AI
        ### Smart Financial Fraud Detection System

        Analyze financial transactions using Machine Learning.

        Enter the transaction details below.
        """
    )

    with gr.Row():

        with gr.Column():

            step = gr.Number(
                label="Transaction Step",
                value=100,
                precision=0
            )

            transaction_type = gr.Dropdown(
                choices=[
                    "CASH_OUT",
                    "PAYMENT",
                    "CASH_IN",
                    "TRANSFER",
                    "DEBIT"
                ],
                label="Transaction Type",
                value="TRANSFER"
            )

            amount = gr.Number(
                label="Transaction Amount",
                value=50000,
                minimum=0
            )

            oldbalanceOrg = gr.Number(
                label="Sender's Previous Balance",
                value=100000,
                minimum=0
            )

            oldbalanceDest = gr.Number(
                label="Receiver's Previous Balance",
                value=20000,
                minimum=0
            )

            predict_button = gr.Button(
                "Analyze Transaction",
                variant="primary"
            )

        with gr.Column():

            gr.Markdown("### Fraud Detection Results")

            fraud_result = gr.Textbox(
                label="Transaction Status"
            )

            fraud_probability = gr.Textbox(
                label="Fraud Probability"
            )

            estimated_amount = gr.Textbox(
                label="Estimated Transaction Amount"
            )

    gr.Markdown(
        """
        ---
        **Note:** Fraud probability is the model's estimated score,
        not a guarantee. The amount prediction is an analytical
        estimate and does not replace the actual transaction amount.
        """
    )

    predict_button.click(
        fn=predict_transaction,
        inputs=[
            step,
            transaction_type,
            amount,
            oldbalanceOrg,
            oldbalanceDest
        ],
        outputs=[
            fraud_result,
            fraud_probability,
            estimated_amount
        ]
    )


# =====================================
# LAUNCH APPLICATION
# =====================================

if __name__ == "__main__":
    app.launch()
