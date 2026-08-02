
import os
import json
import pandas as pd

PROJECT_DIR = "tourism_project"
DATA_DIR = os.path.join(PROJECT_DIR, "data")
SOURCE_PATH = os.path.join(DATA_DIR, "tourism.csv")
REGISTER_PATH = os.path.join(DATA_DIR, "dataset_registration.json")

EXPECTED_COLUMNS = [
    "CustomerID",
    "ProdTaken",
    "Age",
    "TypeofContact",
    "CityTier",
    "DurationOfPitch",
    "Occupation",
    "Gender",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "ProductPitched",
    "PreferredPropertyStar",
    "MaritalStatus",
    "NumberOfTrips",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "Designation",
    "MonthlyIncome",
    "Unnamed: 0",
]

if not os.path.exists(SOURCE_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {SOURCE_PATH}"
    )

df = pd.read_csv(SOURCE_PATH)

missing_columns = [
    column for column in EXPECTED_COLUMNS
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing expected columns: {missing_columns}"
    )

missing_values = int(df.isna().sum().sum())

if missing_values > 0:
    raise ValueError(
        f"Dataset contains {missing_values} missing values."
    )

class_counts = df["ProdTaken"].value_counts().sort_index()

class_distribution = {
    str(int(index)): int(value)
    for index, value in class_counts.items()
}

registration = {
    "dataset": SOURCE_PATH,
    "rows": int(df.shape[0]),
    "columns": int(df.shape[1]),
    "missing_values": missing_values,
    "target_column": "ProdTaken",
    "class_distribution": class_distribution,
}

with open(REGISTER_PATH, "w", encoding="utf-8") as file:
    json.dump(registration, file, indent=2)

print("Dataset registered successfully.")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print(f"Missing values: {missing_values}")

print("\nClass distribution:")
for class_value, count in class_distribution.items():
    percentage = count / len(df) * 100
    print(
        f"Class {class_value}: "
        f"{count} ({percentage:.2f}%)"
    )

print("\nRegistration file:", REGISTER_PATH)
