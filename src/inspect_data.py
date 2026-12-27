import pandas as pd

diabetes = pd.read_csv("data/raw/diabetes.csv")
heart = pd.read_csv("data/raw/heart.csv")
stroke = pd.read_csv("data/raw/stroke.csv")


def inspect_dataset(data, name, target):

    print(f"\n{'=' * 50}")
    print(f"{name} DATASET")
    print("=" * 50)

    print("\nFirst five rows:")
    print(data.head())

    print("\nDataset dimensions:")
    print(data.shape)

    print("\nColumn names:")
    print(data.columns.tolist())

    print("\nMissing values:")
    print(data.isnull().sum())

    print("\nData types:")
    print(data.dtypes)

    print("\nTarget distribution:")
    print(data[target].value_counts())

    print("\nTarget percentages:")
    print(data[target].value_counts(normalize=True) * 100)


inspect_dataset(diabetes, "Diabetes", "diabetes")

inspect_dataset(heart, "Heart Disease", "target")

inspect_dataset(stroke, "Stroke", "stroke")