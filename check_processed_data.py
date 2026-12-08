
import pandas as pd
from pathlib import Path

data_path = Path("data/processed")

files = ["train.csv", "validation.csv", "test.csv"]

for file in files:
    print("\n" + "=" * 50)
    print("CHECKING:", file)
    print("=" * 50)

    df = pd.read_csv(data_path / file)

    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nFraud distribution:")
    print(df["isFraud"].value_counts())

print("\nAll dataset checks completed!")
