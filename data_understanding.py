
import pandas as pd
import os

# Dataset location
file_path = "data/raw/PS_20174392719_1491204439457_log.csv"

# Check whether the dataset exists
if not os.path.exists(file_path):
    print("Dataset not found!")
else:
    print("Dataset found successfully!")

    # Load dataset
    df = pd.read_csv(file_path)

    # Display first five rows
    print("\nFIRST FIVE ROWS:")
    print(df.head())

    # Dataset shape
    print("\nDATASET SHAPE:")
    print(df.shape)

    # Column names
    print("\nCOLUMN NAMES:")
    print(df.columns.tolist())

    # Dataset information
    print("\nDATASET INFORMATION:")
    df.info()

    # Missing values
    print("\nMISSING VALUES:")
    print(df.isnull().sum())

    # Statistical summary
    print("\nSTATISTICAL SUMMARY:")
    print(df.describe())

    # Fraud distribution
    print("\nFRAUD DISTRIBUTION:")
    print(df["isFraud"].value_counts())

    print("\nDATASET UNDERSTANDING COMPLETED!")
