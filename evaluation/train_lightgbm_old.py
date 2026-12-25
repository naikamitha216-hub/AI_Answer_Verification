"""
Train LightGBM for descriptive answer grading.
"""

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error

from lightgbm import LGBMRegressor

from evaluation.feature_extraction import (
    extract_dataset_features,
    FEATURE_COLUMNS
)


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    ROOT, "dataset", "answer_grading_dataset.csv"
)

MODEL_DIR = os.path.join(ROOT, "models")

MODEL_PATH = os.path.join(
    MODEL_DIR, "lightgbm_model.joblib"
)


def load_dataset():

    data = pd.read_csv(DATA_PATH)

    required = [
        "question_id",
        "answer_key",
        "student_answer",
        "max_marks",
        "teacher_marks"
    ]

    for column in required:
        if column not in data.columns:
            raise ValueError(
                f"Missing dataset column: {column}"
            )

    data = data.dropna(subset=required).copy()

    data["max_marks"] = pd.to_numeric(
        data["max_marks"], errors="coerce"
    )

    data["teacher_marks"] = pd.to_numeric(
        data["teacher_marks"], errors="coerce"
    )

    data = data.dropna(
        subset=["max_marks", "teacher_marks"]
    )

    if (data["max_marks"] <= 0).any():
        raise ValueError("Maximum marks must be positive.")

    if (
        (data["teacher_marks"] < 0)
        | (data["teacher_marks"] > data["max_marks"])
    ).any():
        raise ValueError(
            "Teacher marks must be between zero and maximum marks."
        )

    if len(data) < 50:
        raise ValueError(
            "At least 50 teacher-verified answers are required."
        )

    if data["question_id"].nunique() < 5:
        raise ValueError(
            "At least 5 distinct question IDs are required."
        )

    return data


def main():

    print("\nLOADING DATASET...")

    data = load_dataset()

    print("Total answers:", len(data))

    print("\nEXTRACTING FEATURES...")

    X = extract_dataset_features(data)

    y = (
        data["teacher_marks"].to_numpy()
        / data["max_marks"].to_numpy()
    )

    groups = data["question_id"].astype(str).to_numpy()

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    model = LGBMRegressor(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=-1,
        min_child_samples=10,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        verbose=-1,
        n_jobs=-1
    )

    print("\nTRAINING LIGHTGBM MODEL...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    predicted_marks = np.clip(
        predictions, 0, 1
    )

    mae = mean_absolute_error(
        y_test, predicted_marks
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test, predicted_marks
        )
    )

    print("\nLIGHTGBM EVALUATION")
    print("-" * 40)

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))

    os.makedirs(MODEL_DIR, exist_ok=True)

    artifact = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "model_name": "LightGBM",
        "target": "normalized_teacher_marks",
        "test_question_ids": sorted(
            set(groups[test_idx])
        ),
        "metrics": {
            "mae_normalized": float(mae),
            "rmse_normalized": float(rmse)
        }
    }

    joblib.dump(artifact, MODEL_PATH)

    print("\nLIGHTGBM MODEL SAVED:")
    print(MODEL_PATH)


if __name__ == "__main__":
    main()