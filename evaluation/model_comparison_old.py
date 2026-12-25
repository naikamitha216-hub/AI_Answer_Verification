"""
Compare MLP and LightGBM for descriptive answer grading.
"""

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error

from evaluation.feature_extraction import (
    extract_dataset_features,
    FEATURE_COLUMNS
)


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    ROOT, "dataset", "answer_grading_dataset.csv"
)

MODEL_DIR = os.path.join(ROOT, "models")


def load_artifact(filename):

    path = os.path.join(MODEL_DIR, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing model: {path}"
        )

    return joblib.load(path)


def main():

    print("\nLOADING DATASET...")

    data = pd.read_csv(DATA_PATH)

    required = [
        "question_id",
        "answer_key",
        "student_answer",
        "max_marks",
        "teacher_marks"
    ]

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

    if len(data) < 50 or data["question_id"].nunique() < 5:
        raise ValueError(
            "Need at least 50 valid answers across "
            "5 distinct question IDs."
        )

    print("\nEXTRACTING FEATURES...")

    X = extract_dataset_features(data)

    max_marks = data["max_marks"].to_numpy()

    y = (
        data["teacher_marks"].to_numpy()
        / max_marks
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

    X_test = X.iloc[test_idx]

    actual_marks = data["teacher_marks"].to_numpy()[test_idx]

    test_max_marks = max_marks[test_idx]

    mlp_artifact = load_artifact(
        "mlp_model.joblib"
    )

    lgbm_artifact = load_artifact(
        "lightgbm_model.joblib"
    )

    expected_groups = sorted(set(groups[test_idx]))

    if (
        mlp_artifact.get("test_question_ids") != expected_groups
        or lgbm_artifact.get("test_question_ids") != expected_groups
    ):
        raise ValueError(
            "Model artifacts were trained using a different "
            "test split. Retrain both models."
        )

    models = {
        "MLP": mlp_artifact["model"],
        "LightGBM": lgbm_artifact["model"]
    }

    results = []

    print("\nMODEL COMPARISON")
    print("=" * 65)

    for name, model in models.items():

        normalized_predictions = model.predict(X_test)

        normalized_predictions = np.clip(
            normalized_predictions, 0, 1
        )

        raw_marks = (
            normalized_predictions * test_max_marks
        )

        predicted_marks = np.clip(
            np.round(raw_marks * 2) / 2,
            0,
            test_max_marks
        )

        mae = mean_absolute_error(
            actual_marks, predicted_marks
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual_marks, predicted_marks
            )
        )

        exact = np.mean(
            np.isclose(
                actual_marks,
                predicted_marks,
                atol=0.01
            )
        )

        within_one = np.mean(
            np.abs(
                actual_marks - predicted_marks
            ) <= 1.0
        )

        results.append({
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "Exact Agreement": exact * 100,
            "Within 1 Mark": within_one * 100
        })

    report = pd.DataFrame(results)

    print(
        report.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}"
        )
    )

    output_path = os.path.join(
        ROOT,
        "models",
        "model_comparison.csv"
    )

    report.to_csv(
        output_path,
        index=False
    )

    print("\nComparison saved to:")
    print(output_path)

    print(
        "\nLower MAE and RMSE indicate smaller prediction errors."
    )


if __name__ == "__main__":
    main()