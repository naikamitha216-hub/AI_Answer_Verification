import pandas as pd
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LinearRegression


BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = (
    BASE_DIR
    / "datasets"
    / "prepared"
    / "ASAG2024"
)

OUTPUT_DIR = (
    BASE_DIR
    / "datasets"
    / "prepared"
    / "experiments"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_dataset(filename):

    file_path = DATA_DIR / filename

    data = pd.read_csv(file_path)

    required_columns = [
        "provided_answer",
        "reference_answer",
        "normalized_grade"
    ]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(
                f"Missing column: {column} in {filename}"
            )

    data["provided_answer"] = (
        data["provided_answer"].fillna("").astype(str)
    )

    data["reference_answer"] = (
        data["reference_answer"].fillna("").astype(str)
    )

    data["normalized_grade"] = pd.to_numeric(
        data["normalized_grade"],
        errors="coerce"
    )

    original_count = len(data)

    data = data.dropna(
        subset=["normalized_grade"]
    ).copy()

    data = data[
        (data["provided_answer"].str.strip() != "")
        & (data["reference_answer"].str.strip() != "")
        & (data["normalized_grade"].between(0, 1))
    ].copy()

    print(f"\nLoaded: {filename}")
    print("Original records:", original_count)
    print("Valid records:", len(data))
    print("Excluded records:", original_count - len(data))

    return data


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    mae = np.mean(np.abs(actual - predicted))

    rmse = np.sqrt(
        np.mean((actual - predicted) ** 2)
    )

    pearson = pd.Series(actual).corr(
        pd.Series(predicted),
        method="pearson"
    )

    spearman = pd.Series(actual).corr(
        pd.Series(predicted),
        method="spearman"
    )

    return mae, rmse, pearson, spearman


def print_metrics(title, actual, predicted):

    metrics = calculate_metrics(actual, predicted)

    print(f"\n{title}")
    print("--------------------------------")

    print("MAE:", round(metrics[0], 4))
    print("RMSE:", round(metrics[1], 4))
    print("Pearson:", round(metrics[2], 4))
    print("Spearman:", round(metrics[3], 4))


def generate_similarity(data, model):

    reference_embeddings = model.encode(
        data["reference_answer"].tolist(),
        normalize_embeddings=True,
        batch_size=128,
        show_progress_bar=True
    )

    student_embeddings = model.encode(
        data["provided_answer"].tolist(),
        normalize_embeddings=True,
        batch_size=128,
        show_progress_bar=True
    )

    similarities = np.sum(
        reference_embeddings * student_embeddings,
        axis=1
    )

    return similarities


def main():

    print("\n========== ASAG2024 GRADING EXPERIMENT ==========")

    # 1. Load all three datasets

    train_data = load_dataset("train.csv")
    validation_data = load_dataset("validation.csv")
    test_data = load_dataset("test.csv")

    # 2. Load MiniLM

    print("\nLoading MiniLM model...")

    model = SentenceTransformer(MODEL_NAME)

    # 3. Generate similarity scores

    print("\nGenerating training similarities...")

    train_data["cosine_similarity"] = generate_similarity(
        train_data, model
    )

    print("\nGenerating validation similarities...")

    validation_data["cosine_similarity"] = generate_similarity(
        validation_data, model
    )

    print("\nGenerating testing similarities...")

    test_data["cosine_similarity"] = generate_similarity(
        test_data, model
    )

    # 4. Create simple baseline scores

    for data in [
        train_data,
        validation_data,
        test_data
    ]:

        data["baseline_score"] = (
            data["cosine_similarity"] + 1
        ) / 2

    # 5. Train calibration model using training data only

    print("\nTraining score calibration model...")

    X_train = train_data[
        ["cosine_similarity"]
    ]

    y_train = train_data["normalized_grade"]

    regressor = LinearRegression()

    regressor.fit(X_train, y_train)

    print("Training completed.")

    # 6. Predict validation and test scores

    validation_predictions = np.clip(
        regressor.predict(
            validation_data[["cosine_similarity"]]
        ),
        0,
        1
    )

    test_predictions = np.clip(
        regressor.predict(
            test_data[["cosine_similarity"]]
        ),
        0,
        1
    )

    validation_data["predicted_score"] = (
        validation_predictions
    )

    test_data["predicted_score"] = (
        test_predictions
    )

    train_data["predicted_score"] = np.nan

    # 7. Evaluate validation dataset

    print("\n========== VALIDATION RESULTS ==========")

    print_metrics(
        "Similarity baseline",
        validation_data["normalized_grade"],
        validation_data["baseline_score"]
    )

    print_metrics(
        "Calibrated MiniLM model",
        validation_data["normalized_grade"],
        validation_data["predicted_score"]
    )

    # 8. Evaluate test dataset

    print("\n========== TEST RESULTS ==========")

    print_metrics(
        "Similarity baseline",
        test_data["normalized_grade"],
        test_data["baseline_score"]
    )

    print_metrics(
        "Calibrated MiniLM model",
        test_data["normalized_grade"],
        test_data["predicted_score"]
    )

    # 9. Save predictions

    train_data["dataset_split"] = "train"
    validation_data["dataset_split"] = "validation"
    test_data["dataset_split"] = "test"

    all_results = pd.concat(
        [
            train_data,
            validation_data,
            test_data
        ],
        ignore_index=True
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        OUTPUT_DIR
        / "asag2024_grading_predictions.csv"
    )

    all_results.to_csv(
        output_file,
        index=False
    )

    print("\nPredictions saved at:")
    print(output_file)

    print("\n========== EXPERIMENT COMPLETED ==========")


if __name__ == "__main__":
    main()