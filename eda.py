
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Dataset path
file_path = "data/raw/PS_20174392719_1491204439457_log.csv"

# Select only required columns
columns = [
    "step",
    "type",
    "amount",
    "isFraud"
]

print("Loading dataset...")

df = pd.read_csv(file_path, usecols=columns)

print("Dataset loaded successfully!")

# --------------------------------
# 1. FRAUD DISTRIBUTION
# --------------------------------

print("\n1. Fraud Distribution")

fraud_counts = df["isFraud"].value_counts()

print(fraud_counts)

plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="isFraud")

plt.title("Fraud vs Legitimate Transactions")
plt.xlabel("Transaction Class (0 = Legitimate, 1 = Fraud)")
plt.ylabel("Number of Transactions")

plt.tight_layout()
plt.savefig("reports/fraud_distribution.png")
plt.show()


# --------------------------------
# 2. TRANSACTION TYPE ANALYSIS
# --------------------------------

print("\n2. Transaction Type Analysis")

type_counts = df["type"].value_counts()

print(type_counts)

plt.figure(figsize=(9, 5))

sns.countplot(data=df, x="type")

plt.title("Transaction Types Distribution")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")

plt.tight_layout()
plt.savefig("reports/transaction_types.png")
plt.show()


# --------------------------------
# 3. PREPARE VISUALIZATION SAMPLE
# --------------------------------

print("\nPreparing visualization sample...")

fraud_data = df[df["isFraud"] == 1]

legitimate_data = df[df["isFraud"] == 0].sample(
    n=100000,
    random_state=42
)

sample_df = pd.concat(
    [fraud_data, legitimate_data]
)

print("Sample size:", sample_df.shape)


# --------------------------------
# 4. TRANSACTION AMOUNT ANALYSIS
# --------------------------------

print("\n4. Transaction Amount Analysis")

plt.figure(figsize=(9, 5))

sns.histplot(
    data=sample_df,
    x="amount",
    hue="isFraud",
    bins=50,
    element="step",
    stat="density",
    common_norm=False
)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Density")

plt.tight_layout()
plt.savefig("reports/transaction_amount.png")
plt.show()


# --------------------------------
# 5. FRAUD BY TRANSACTION TYPE
# --------------------------------

print("\n5. Fraud by Transaction Type")

fraud_by_type = pd.crosstab(
    df["type"],
    df["isFraud"]
)

print(fraud_by_type)

fraud_by_type.plot(
    kind="bar",
    figsize=(9, 5)
)

plt.title("Fraud vs Legitimate by Transaction Type")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=30)

plt.tight_layout()
plt.savefig("reports/fraud_by_type.png")
plt.show()


# --------------------------------
# 6. FRAUD AMOUNT COMPARISON
# --------------------------------

print("\n6. Fraud Amount Comparison")

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=sample_df,
    x="isFraud",
    y="amount"
)

plt.title("Transaction Amount: Fraud vs Legitimate")
plt.xlabel("Transaction Class")
plt.ylabel("Transaction Amount")

plt.tight_layout()
plt.savefig("reports/fraud_amount_boxplot.png")
plt.show()


print("\nEDA COMPLETED SUCCESSFULLY!")

print("\nCharts saved inside the reports folder.")
