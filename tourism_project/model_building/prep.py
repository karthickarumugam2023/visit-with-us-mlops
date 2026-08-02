
import os
import pandas as pd

from sklearn.model_selection import train_test_split


PROJECT_DIR = "tourism_project"
DATA_DIR = os.path.join(PROJECT_DIR, "data")

SOURCE_PATH = os.path.join(
    DATA_DIR,
    "tourism.csv"
)


# ---------------------------------------------------------
# 1. Load dataset
# ---------------------------------------------------------
if not os.path.exists(SOURCE_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {SOURCE_PATH}"
    )

df_raw = pd.read_csv(SOURCE_PATH)

print(
    "Dataset shape:",
    df_raw.shape
)


# ---------------------------------------------------------
# 2. Basic cleaning
# ---------------------------------------------------------
df = df_raw.drop(
    columns=["Unnamed: 0", "CustomerID"],
    errors="ignore"
).copy()

df["Gender"] = df["Gender"].replace({
    "Fe Male": "Female"
})

df["MaritalStatus"] = df["MaritalStatus"].replace({
    "Unmarried": "Single"
})


# ---------------------------------------------------------
# 3. Separate features and target
# ---------------------------------------------------------
if "ProdTaken" not in df.columns:
    raise ValueError(
        "Target column 'ProdTaken' not found."
    )

X = df.drop(
    columns=["ProdTaken"]
)

y = df["ProdTaken"]


# ---------------------------------------------------------
# 4. Stratified train/test split
# ---------------------------------------------------------
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ---------------------------------------------------------
# 5. Save prepared datasets
# ---------------------------------------------------------
Xtrain.to_csv(
    os.path.join(DATA_DIR, "Xtrain.csv"),
    index=False
)

Xtest.to_csv(
    os.path.join(DATA_DIR, "Xtest.csv"),
    index=False
)

ytrain.to_csv(
    os.path.join(DATA_DIR, "ytrain.csv"),
    index=False
)

ytest.to_csv(
    os.path.join(DATA_DIR, "ytest.csv"),
    index=False
)


# ---------------------------------------------------------
# 6. Validation output
# ---------------------------------------------------------
print(
    "Training shape:",
    Xtrain.shape
)

print(
    "Testing shape :",
    Xtest.shape
)

print(
    "Train target ratio:",
    round(float(ytrain.mean()), 4)
)

print(
    "Test target ratio :",
    round(float(ytest.mean()), 4)
)

print(
    "\nTrain/test datasets saved successfully."
)
