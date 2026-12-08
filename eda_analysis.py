
import pandas as pd

file_path = "data/raw/PS_20174392719_1491204439457_log.csv"

print("Loading dataset...")

df = pd.read_csv(
    file_path,
    usecols=["step", "type", "amount", "oldbalanceOrg",
             "oldbalanceDest", "isFraud"]
)

# 1. Fraud rate by transaction type

print("\nFRAUD RATE BY TRANSACTION TYPE")

fraud_rate = df.groupby("type")["isFraud"].agg(
    ["count", "sum", "mean"]
)

fraud_rate.columns = [
    "Total Transactions",
    "Fraud Transactions",
    "Fraud Rate"
]

fraud_rate["Fraud Rate"] *= 100

print(fraud_rate.round(4))


# 2. Transaction amount statistics

print("\nTRANSACTION AMOUNT STATISTICS")

amount_stats = df.groupby("isFraud")["amount"].agg(
    ["count", "mean", "median", "min", "max"]
)

print(amount_stats)


# 3. Transaction type amount statistics

print("\nAVERAGE AMOUNT BY TRANSACTION TYPE")

print(
    df.groupby("type")["amount"]
    .mean()
    .sort_values(ascending=False)
)


# 4. Fraud transaction amount statistics

print("\nFRAUD TRANSACTION AMOUNTS")

fraud_df = df[df["isFraud"] == 1]

print(fraud_df["amount"].describe())


# 5. Time analysis

print("\nTRANSACTION TIME INFORMATION")

print("Minimum step:", df["step"].min())
print("Maximum step:", df["step"].max())
print("Unique steps:", df["step"].nunique())

fraud_by_step = fraud_df.groupby("step").size()

print("\nSteps with highest fraud counts:")

print(fraud_by_step.sort_values(ascending=False).head(10))


print("\nADDITIONAL EDA COMPLETED!")
