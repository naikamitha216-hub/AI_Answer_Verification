"""
Predict descriptive answer marks using MLP and LightGBM.
The selected model is loaded from model_selection.json.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd

from evaluation.feature_extraction import (
    extract_features,
    FEATURE_COLUMNS
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models")


def load_model(filename):
    path = os.path.join(MODEL_DIR, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")

    if os.path.getsize(path) == 0:
        raise ValueError(f"Model file is empty: {filename}")

    artifact = joblib.load(path)

    if "model" not in artifact:
        raise ValueError(f"Invalid model artifact: {filename}")

    if artifact.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError(f"Feature mismatch in {filename}")

    return artifact


def load_model_selection():
    path = os.path.join(MODEL_DIR, "model_selection.json")

    if not os.path.exists(path):
        raise FileNotFoundError(
            "model_selection.json not found. "
            "Run: python -m evaluation.model_comparison"
        )

    with open(path, "r", encoding="utf-8") as file:
        selection = json.load(file)

    selected = None

    for key in (
        "selected_model",
        "best_model",
        "model_name",
        "selected"
    ):
        value = selection.get(key)

        if isinstance(value, str) and value.strip():
            selected = value.strip()
            break

    if selected is None:
        raise ValueError(
            "Could not identify the selected model in "
            "models/model_selection.json. Check its contents."
        )

    normalized_name = (
        selected.lower()
        .replace("_", "")
        .replace("-", "")
    )

    if "lightgbm" in normalized_name or normalized_name == "lgbm":
        return "LightGBM"

    if "mlp" in normalized_name:
        return "MLP"

    raise ValueError(
        f"Unknown selected model: {selected}"
    )


def predict_one(artifact, features, max_marks):
    model = artifact["model"]

    X = pd.DataFrame(
        [features],
        columns=FEATURE_COLUMNS
    )

    normalized_prediction = float(model.predict(X)[0])

    normalized_prediction = float(
        np.clip(normalized_prediction, 0, 1)
    )

    raw_marks = normalized_prediction * max_marks

    suggested_marks = np.clip(
        np.round(raw_marks * 2) / 2,
        0,
        max_marks
    )

    return {
        "normalized_score": round(normalized_prediction, 4),
        "raw_marks": round(float(raw_marks), 3),
        "suggested_marks": float(suggested_marks),
        "max_marks": float(max_marks)
    }


def predict_all(answer_key, student_answer, max_marks):

    answer_key = str(answer_key).strip()
    student_answer = str(student_answer).strip()

    if not answer_key:
        raise ValueError("Answer key cannot be empty.")

    if not student_answer:
        raise ValueError("Student answer cannot be empty.")

    try:
        max_marks = float(max_marks)
    except (TypeError, ValueError):
        raise ValueError("Maximum marks must be numeric.")

    if not np.isfinite(max_marks) or max_marks <= 0:
        raise ValueError("Maximum marks must be positive.")

    # Extract the six features used during training.
    features = extract_features(
        answer_key,
        student_answer
    )

    # Load both trained models.
    mlp_artifact = load_model("mlp_model.joblib")

    lightgbm_artifact = load_model(
        "lightgbm_model.joblib"
    )

    # Generate predictions from both models.
    mlp_result = predict_one(
        mlp_artifact,
        features,
        max_marks
    )

    lightgbm_result = predict_one(
        lightgbm_artifact,
        features,
        max_marks
    )

    # Load the model selected using validation performance.
    selected_model = load_model_selection()

    if selected_model == "LightGBM":
        selected_result = lightgbm_result
    else:
        selected_result = mlp_result

    return {
        "features": features,
        "mlp": mlp_result,
        "lightgbm": lightgbm_result,
        "model_selection": selected_model,
        "selected_prediction": selected_result,
        "suggested_marks": selected_result["suggested_marks"]
    }


if __name__ == "__main__":

    answer_key = (
        "Photosynthesis is the process by which "
        "plants prepare food using sunlight."
    )

    student_answer = (
        "Plants use sunlight to prepare their food."
    )

    result = predict_all(
        answer_key,
        student_answer,
        max_marks=5
    )

    print("\nANSWER GRADING PREDICTIONS")
    print("=" * 45)

    print("\nFEATURES:")

    for name, value in result["features"].items():
        print(f"{name}: {value}")

    print("\nMLP PREDICTION:")
    print(result["mlp"])

    print("\nLIGHTGBM PREDICTION:")
    print(result["lightgbm"])

    print("\nSELECTED MODEL:")
    print(result["model_selection"])

    print("\nSELECTED MODEL PREDICTION:")
    print(result["selected_prediction"])

    print("\nFINAL SUGGESTED MARKS:")
    print(
        f'{result["suggested_marks"]} / '
        f'{result["selected_prediction"]["max_marks"]}'
    )
