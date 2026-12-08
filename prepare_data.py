
import pandas as pd
from pathlib import Path

# --------------------------------
# 1. FILE PATHS
# --------------------------------

input_path = Path(
    "data/raw/PS_20174392719_1491204439457_log.csv"
)

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

# --------------------------------
# 2. SELECT REQUIRED COLUMNS
# --------------------------------

selected_columns = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "isFraud"
]

print("Starting data preprocessing...")

# --------------------------------
# 3. DEFINE CHRONOLOGICAL SPLITS
# --------------------------------

splits = {
    "train": (1, 520),
    "validation": (521, 631),
    "test": (632, 743)
}

# Remove old output files to avoid duplicate records
for split_name in splits:
    output_file = output_dir / f"{split_name}.csv"

    if output_file.exists():
        output_file.unlink()

# --------------------------------
# 4. PROCESS DATA IN CHUNKS
# --------------------------------

row_counts = {
    name: 0 for name in splits
}

fraud_counts = {
    name: 0 for name in splits
}

print("\nReading dataset in chunks...")

for chunk in pd.read_csv(
    input_path,
    usecols=selected_columns,
    chunksize=250000
):

    for split_name, (start, end) in splits.items():

        mask = (
            (chunk["step"] >= start) &
            (chunk["step"] <= end)
        )

        split_data = chunk.loc[mask, selected_columns]

        if not split_data.empty:

            output_file = output_dir / f"{split_name}.csv"

            split_data.to_csv(
                output_file,
                mode="a",
                header=not output_file.exists(),
                index=False
            )

            row_counts[split_name] += len(split_data)

            fraud_counts[split_name] += int(
                split_data["isFraud"].sum()
            )

    print("Processed another data chunk...")

# --------------------------------
# 5. DISPLAY RESULTS
# --------------------------------

print("\nPREPROCESSING COMPLETED!")

for split_name in splits:

    total = row_counts[split_name]
    fraud = fraud_counts[split_name]

    fraud_rate = (
        (fraud / total) * 100 if total > 0 else 0
    )

    print(f"\n{split_name.upper()} DATASET")
    print("Total records:", total)
    print("Fraud records:", fraud)
    print("Legitimate records:", total - fraud)
    print("Fraud percentage:", round(fraud_rate, 4), "%")

print("\nProcessed files saved in:", output_dir)
