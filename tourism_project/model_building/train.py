
import os
import json
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from xgboost import XGBClassifier


PROJECT_DIR = "tourism_project"
DATA_DIR = os.path.join(PROJECT_DIR, "data")
EXPERIMENT_DIR = os.path.join(PROJECT_DIR, "experiments")
DEPLOYMENT_DIR = os.path.join(PROJECT_DIR, "deployment")
MLFLOW_DIR = os.path.join(PROJECT_DIR, "mlflow")

for directory in [
    EXPERIMENT_DIR,
    DEPLOYMENT_DIR,
    MLFLOW_DIR,
]:
    os.makedirs(directory, exist_ok=True)


# Load train/test data
Xtrain = pd.read_csv(
    os.path.join(DATA_DIR, "Xtrain.csv")
)
Xtest = pd.read_csv(
    os.path.join(DATA_DIR, "Xtest.csv")
)
ytrain = pd.read_csv(
    os.path.join(DATA_DIR, "ytrain.csv")
).squeeze("columns")
ytest = pd.read_csv(
    os.path.join(DATA_DIR, "ytest.csv")
).squeeze("columns")

print("Training shape:", Xtrain.shape)
print("Testing shape :", Xtest.shape)


# Preprocessing
numeric_features = [
    c for c in Xtrain.columns
    if Xtrain[c].dtype != "object"
]

categorical_features = [
    c for c in Xtrain.columns
    if Xtrain[c].dtype == "object"
]

preprocessor = ColumnTransformer([
    (
        "num",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]),
        numeric_features,
    ),
    (
        "cat",
        Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]),
        categorical_features,
    ),
])


# XGBoost
scale_pos_weight = (
    (ytrain == 0).sum() /
    (ytrain == 1).sum()
)

classifier = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    scale_pos_weight=scale_pos_weight,
    n_jobs=2,
)

model_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("xgbclassifier", classifier),
])


# Hyperparameter tuning
param_grid = {
    "xgbclassifier__n_estimators": [100, 200],
    "xgbclassifier__max_depth": [3, 5],
    "xgbclassifier__learning_rate": [0.05, 0.1],
}

grid_search = GridSearchCV(
    model_pipeline,
    param_grid,
    cv=3,
    scoring="f1",
    n_jobs=2,
    return_train_score=True,
)


# MLflow
mlflow_db = os.path.abspath(
    os.path.join(MLFLOW_DIR, "mlflow.db")
)

mlflow.set_tracking_uri(
    "sqlite:///" + mlflow_db
)

mlflow.set_experiment(
    "Tourism_Package_Purchase"
)


with mlflow.start_run(
    run_name="xgboost_gridsearch"
) as run:

    print("Starting GridSearchCV...")

    grid_search.fit(Xtrain, ytrain)

    best_model = grid_search.best_estimator_

    print("\nBest parameters:")
    print(grid_search.best_params_)

    print(
        "Best cross-validation F1:",
        round(grid_search.best_score_, 4),
    )


    # Evaluation
    classification_threshold = 0.50

    train_probability = (
        best_model.predict_proba(Xtrain)[:, 1]
    )

    test_probability = (
        best_model.predict_proba(Xtest)[:, 1]
    )

    train_prediction = (
        train_probability >= classification_threshold
    ).astype(int)

    test_prediction = (
        test_probability >= classification_threshold
    ).astype(int)

    metrics = {
        "test_accuracy": accuracy_score(
            ytest,
            test_prediction,
        ),
        "test_precision": precision_score(
            ytest,
            test_prediction,
        ),
        "test_recall": recall_score(
            ytest,
            test_prediction,
        ),
        "test_f1": f1_score(
            ytest,
            test_prediction,
        ),
        "test_roc_auc": roc_auc_score(
            ytest,
            test_probability,
        ),
        "train_accuracy": accuracy_score(
            ytrain,
            train_prediction,
        ),
        "train_f1": f1_score(
            ytrain,
            train_prediction,
        ),
    }


    # Tuning results
    results = pd.DataFrame(
        grid_search.cv_results_
    )[[
        "params",
        "mean_test_score",
        "std_test_score",
        "mean_train_score",
        "rank_test_score",
    ]].sort_values(
        "rank_test_score"
    )

    tuning_path = os.path.join(
        EXPERIMENT_DIR,
        "tuning_results.csv",
    )

    results.to_csv(
        tuning_path,
        index=False,
    )


    # Best run metadata
    best_run = {
        "best_params": grid_search.best_params_,
        "metrics": metrics,
        "classification_threshold":
            classification_threshold,
        "scale_pos_weight":
            float(scale_pos_weight),
        "mlflow_run_id":
            run.info.run_id,
    }

    best_run_path = os.path.join(
        EXPERIMENT_DIR,
        "best_run.json",
    )

    with open(best_run_path, "w") as f:
        json.dump(
            best_run,
            f,
            indent=2,
        )


    # MLflow parameters
    mlflow.log_params({
        "learning_rate":
            grid_search.best_params_[
                "xgbclassifier__learning_rate"
            ],
        "max_depth":
            grid_search.best_params_[
                "xgbclassifier__max_depth"
            ],
        "n_estimators":
            grid_search.best_params_[
                "xgbclassifier__n_estimators"
            ],
        "cv_folds": 3,
        "classification_threshold":
            classification_threshold,
        "scale_pos_weight":
            float(scale_pos_weight),
    })


    # MLflow metrics
    mlflow.log_metrics({
        key: float(value)
        for key, value in metrics.items()
    })


    # MLflow artifacts
    mlflow.log_artifact(
        tuning_path,
        artifact_path="experiments",
    )

    mlflow.log_artifact(
        best_run_path,
        artifact_path="experiments",
    )


    # Save deployment model
    model_path = os.path.join(
        DEPLOYMENT_DIR,
        "best_tourism_model.joblib",
    )

    joblib.dump(
        best_model,
        model_path,
    )


    # Register model
    mlflow.sklearn.log_model(
    sk_model=best_model,
    name="tourism_model",
    registered_model_name="TourismPackagePurchaseModel",
    skops_trusted_types=[
        "numpy.dtype",
        "sklearn.compose._column_transformer._RemainderColsList",
        "xgboost.core.Booster",
        "xgboost.sklearn.XGBClassifier",
    ],
)


    print("\nEvaluation metrics:")

    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

    print("\nMLflow run ID:")
    print(run.info.run_id)

    print("\nRegistered model:")
    print("TourismPackagePurchaseModel")

    print("\nBest model saved to:")
    print(model_path)

    print("\nTraining pipeline completed successfully.")
