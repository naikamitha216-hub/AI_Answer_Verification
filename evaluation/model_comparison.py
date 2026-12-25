"""
Compare MLP and LightGBM using validation data.
Select the best model using validation MAE.
Evaluate both models on the untouched test dataset.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd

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

VALIDATION_PATH = os.path.join(DATA_DIR, "validation.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")

MODEL_DIR = os.path.join(ROOT, "models")

MLP_PATH = os.path.join(MODEL_DIR, "mlp_model.joblib")
LIGHTGBM_PATH = os.path.join(MODEL_DIR, "lightgbm_model.joblib")

REPORT_PATH = os.path.join(MODEL_DIR, "model_comparison.csv")
SELECTION_PATH = os.path.join(MODEL_DIR, "model_selection.json")


def load_artifact(path):

    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing model: {path}")

    if os.path.getsize(path) == 0:
        raise ValueError(f"Empty model artifact: {path}")

    artifact = joblib.load(path)

    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ValueError(f"Invalid model artifact: {path}")

    if list(artifact.get("feature_columns", [])) != list(FEATURE_COLUMNS):
        raise ValueError(
            f"Feature mismatch in {path}. Retrain the model."
        )

    return artifact


def verify_questions(data, artifact, split_name):

    actual_questions = sorted(
        data["question_id"].astype(str).unique()
    )

    expected_questions = artifact.get(
        f"{split_name}_question_ids"
    )

    if expected_questions is None:
        raise ValueError(
            f"{artifact.get('model_name')} is missing "
            f"{split_name} question metadata."
        )

    if sorted(expected_questions) != actual_questions:
        raise ValueError(
            f"{artifact.get('model_name')} has a different "
            f"{split_name} dataset. Retrain the model."
        )


def evaluate_model(model, X, y):

    predictions = np.clip(model.predict(X), 0, 1)

    mae = mean_absolute_error(y, predictions)

    rmse = np.sqrt(
        mean_squared_error(y, predictions)
    )

    exact_agreement = np.mean(
        np.isclose(
            np.round(predictions, 2),
            np.round(y, 2),
            atol=0.01
        )
    ) * 100

    within_010 = np.mean(
        np.abs(predictions - y) <= 0.10
    ) * 100

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "Exact Agreement (%)": float(exact_agreement),
        "Within 0.10 (%)": float(within_010)
    }


def main():

    print("\n========== MODEL COMPARISON ==========")

    # 1. Load models
    print("\nLOADING TRAINED MODELS...")

    mlp_artifact = load_artifact(MLP_PATH)
    lightgbm_artifact = load_artifact(LIGHTGBM_PATH)

    models = {
        "MLP": mlp_artifact,
        "LightGBM": lightgbm_artifact
    }

    # 2. Load validation dataset
    print("\nLOADING VALIDATION DATASET...")

    validation_data = load_and_validate_dataset(
        VALIDATION_PATH
    )

    print_dataset_summary(validation_data)

    # 3. Load test dataset
    print("\nLOADING TEST DATASET...")

    test_data = load_and_validate_dataset(TEST_PATH)

    print_dataset_summary(test_data)

    # 4. Verify question separation
    validation_questions = set(
        validation_data["question_id"].astype(str)
    )

    test_questions = set(
        test_data["question_id"].astype(str)
    )

    if validation_questions.intersection(test_questions):
        raise ValueError("Validation/test question leakage detected!")

    print("\nVALIDATION / TEST LEAKAGE CHECK: PASSED")

    # 5. Verify model training metadata
    for name, artifact in models.items():

        verify_questions(
            validation_data,
            artifact,
            "validation"
        )

        training_questions = set(
            artifact["training_question_ids"]
        )

        if training_questions.intersection(test_questions):
            raise ValueError(
                f"{name}: Test questions overlap with training questions."
            )

    print("MODEL DATASET COMPATIBILITY CHECK: PASSED")

    # 6. Extract validation features
    print("\nEXTRACTING VALIDATION FEATURES...")

    X_validation = extract_dataset_features(validation_data)

    y_validation = validation_data[
        "normalized_teacher_marks"
    ].to_numpy()

    # 7. Select best model using validation MAE
    print("\n========== VALIDATION COMPARISON ==========")

    validation_results = {}

    for name, artifact in models.items():

        metrics = evaluate_model(
            artifact["model"],
            X_validation,
            y_validation
        )

        validation_results[name] = metrics

        print(f"\n{name}")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

    selected_model = min(
        validation_results,
        key=lambda name: validation_results[name]["MAE"]
    )

    print("\n========== MODEL SELECTION ==========")
    print("Selected model:", selected_model)
    print(
        "Validation MAE:",
        round(validation_results[selected_model]["MAE"], 4)
    )

    # 8. Save model selection
    os.makedirs(MODEL_DIR, exist_ok=True)

    selection = {
        "selected_model": selected_model,
        "selection_metric": "validation_MAE",
        "validation_results": validation_results
    }

    with open(SELECTION_PATH, "w", encoding="utf-8") as file:
        json.dump(selection, file, indent=4)

    print("\nMODEL SELECTION SAVED:")
    print(SELECTION_PATH)

    # 9. Evaluate both models on untouched test data
    print("\nEXTRACTING TEST FEATURES...")

    X_test = extract_dataset_features(test_data)

    y_test = test_data[
        "normalized_teacher_marks"
    ].to_numpy()

    print("\n========== FINAL TEST RESULTS ==========")

    test_results = []

    for name, artifact in models.items():

        metrics = evaluate_model(
            artifact["model"],
            X_test,
            y_test
        )

        result = {
            "Model": name,
            "Selected": name == selected_model,
            **metrics
        }

        test_results.append(result)

        print(f"\n{name}")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

    # 10. Save final report
    report = pd.DataFrame(test_results)

    report.to_csv(
        REPORT_PATH,
        index=False
    )

    print("\n========== FINAL COMPARISON REPORT ==========")

    print(
        report.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nREPORT SAVED:")
    print(REPORT_PATH)

    print("\nSELECTED MODEL:", selected_model)

    print("\nMODEL COMPARISON COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()