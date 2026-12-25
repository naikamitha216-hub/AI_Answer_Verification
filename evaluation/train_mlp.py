"""
Train MLP for general-purpose descriptive answer grading.
Uses prepared question-grouped training and validation datasets.
"""

import os
import joblib
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from evaluation.feature_extraction import (
    extract_dataset_features,
    FEATURE_COLUMNS
)

from evaluation.dataset_utils import (
    load_and_validate_dataset,
    print_dataset_summary
)


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(
    ROOT,
    "datasets",
    "prepared",
    "ml_training_grouped"
)

TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
VALIDATION_PATH = os.path.join(DATA_DIR, "validation.csv")

MODEL_DIR = os.path.join(ROOT, "models")

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "mlp_model.joblib"
)


def main():

    print("\n========== MLP TRAINING ==========")

    # 1. Load datasets
    print("\nLOADING TRAINING DATASET...")

    train_data = load_and_validate_dataset(TRAIN_PATH)

    print_dataset_summary(train_data)

    print("\nLOADING VALIDATION DATASET...")

    validation_data = load_and_validate_dataset(VALIDATION_PATH)

    print_dataset_summary(validation_data)

    if len(train_data) < 50 or len(validation_data) < 10:
        raise ValueError("Insufficient training or validation records.")

    # 2. Verify question separation
    train_questions = set(
        train_data["question_id"].astype(str)
    )

    validation_questions = set(
        validation_data["question_id"].astype(str)
    )

    overlap = train_questions.intersection(validation_questions)

    if overlap:
        raise ValueError(
            f"Question leakage detected: {len(overlap)} overlapping questions."
        )

    print("\nQUESTION LEAKAGE CHECK: PASSED")

    # 3. Extract training features
    print("\nEXTRACTING TRAINING FEATURES...")

    X_train = extract_dataset_features(train_data)

    y_train = train_data[
        "normalized_teacher_marks"
    ].to_numpy()

    # 4. Extract validation features
    print("\nEXTRACTING VALIDATION FEATURES...")

    X_validation = extract_dataset_features(validation_data)

    y_validation = validation_data[
        "normalized_teacher_marks"
    ].to_numpy()

    # 5. Validate features
    if X_train.isnull().any().any():
        raise ValueError("Training features contain missing values.")

    if X_validation.isnull().any().any():
        raise ValueError("Validation features contain missing values.")

    if list(X_train.columns) != list(FEATURE_COLUMNS):
        raise ValueError("Training feature columns do not match.")

    if list(X_validation.columns) != list(FEATURE_COLUMNS):
        raise ValueError("Validation feature columns do not match.")

    print("\nFEATURES USED:")
    for feature in FEATURE_COLUMNS:
        print("-", feature)

    # 6. Build MLP model
    model = Pipeline([
        ("scaler", StandardScaler()),

        ("mlp", MLPRegressor(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=0.001,
            learning_rate_init=0.001,
            max_iter=500,
            early_stopping=False,
            n_iter_no_change=20,
            random_state=42
        ))
    ])

    # 7. Train model
    print("\nTRAINING MLP MODEL...")

    model.fit(X_train, y_train)

    # 8. Validation prediction
    print("\nEVALUATING ON VALIDATION DATASET...")

    predictions = model.predict(X_validation)

    predictions = np.clip(predictions, 0, 1)

    # 9. Calculate metrics
    mae = mean_absolute_error(
        y_validation,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_validation,
            predictions
        )
    )

    exact_agreement = np.mean(
        np.isclose(
            np.round(predictions, 2),
            np.round(y_validation, 2),
            atol=0.01
        )
    )

    within_10_percent = np.mean(
        np.abs(predictions - y_validation) <= 0.10
    )

    print("\n========== MLP VALIDATION RESULTS ==========")

    print("Normalized MAE:", round(mae, 4))
    print("Normalized RMSE:", round(rmse, 4))
    print("Exact Agreement:", round(exact_agreement * 100, 2), "%")
    print("Within 0.10:", round(within_10_percent * 100, 2), "%")

    # 10. Save trained model
    os.makedirs(MODEL_DIR, exist_ok=True)

    artifact = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "model_name": "MLP",
        "target": "normalized_teacher_marks",

        "training_question_ids": sorted(
            train_questions
        ),

        "validation_question_ids": sorted(
            validation_questions
        ),

        "validation_metrics": {
            "mae_normalized": float(mae),
            "rmse_normalized": float(rmse),
            "exact_agreement": float(exact_agreement),
            "within_10_percent": float(within_10_percent)
        }
    }

    joblib.dump(artifact, MODEL_PATH)

    print("\nMLP MODEL SAVED SUCCESSFULLY:")
    print(MODEL_PATH)

    print("\nMLP TRAINING COMPLETED.")


if __name__ == "__main__":
    main()