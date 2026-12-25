import pandas as pd
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "datasets"
    / "prepared"
    / "mohler_prepared.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "datasets"
    / "prepared"
    / "experiments"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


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
    print("------------------------------")

    print("MAE:", round(metrics[0], 4))
    print("RMSE:", round(metrics[1], 4))
    print("Pearson:", round(metrics[2], 4))
    print("Spearman:", round(metrics[3], 4))


def main():

    print("\n========== MOHLER GRADING EXPERIMENT ==========")

    # 1. Load dataset
    data = pd.read_csv(INPUT_FILE)

    print("\nDataset loaded successfully")
    print("Total records:", len(data))

    required_columns = [
        "desired_answer",
        "student_answer",
        "score_avg"
    ]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(
                f"Required column missing: {column}"
            )

    # 2. Prepare data
    data["desired_answer"] = (
        data["desired_answer"].fillna("").astype(str)
    )

    data["student_answer"] = (
        data["student_answer"].fillna("").astype(str)
    )

    data["score_avg"] = pd.to_numeric(
        data["score_avg"],
        errors="coerce"
    )

    data = data.dropna(
        subset=["score_avg"]
    ).copy()

    data = data[
        (data["desired_answer"].str.strip() != "")
        & (data["student_answer"].str.strip() != "")
        & (data["score_avg"].between(0, 5))
    ].copy()

    print("Valid records:", len(data))

    # 3. Load MiniLM
    print("\nLoading MiniLM model...")

    model = SentenceTransformer(MODEL_NAME)

    # 4. Generate sentence embeddings
    print("\nGenerating embeddings...")

    reference_answers = data[
        "desired_answer"
    ].tolist()

    student_answers = data[
        "student_answer"
    ].tolist()

    reference_embeddings = model.encode(
        reference_answers,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    student_embeddings = model.encode(
        student_answers,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    # 5. Calculate cosine similarity
    similarities = np.sum(
        reference_embeddings * student_embeddings,
        axis=1
    )

    data["cosine_similarity"] = similarities

    # Convert cosine similarity to a simple 0-5 baseline
    data["baseline_score"] = (
        (data["cosine_similarity"] + 1) / 2
    ) * 5

    # 6. Split into training and testing records
    indices = np.arange(len(data))

    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.20,
        random_state=42
    )

    train_data = data.iloc[train_indices]
    test_data = data.iloc[test_indices]

    print("\nTraining records:", len(train_data))
    print("Testing records:", len(test_data))

    # 7. Train a score calibration model
    X_train = train_data[
        ["cosine_similarity"]
    ]

    y_train = train_data["score_avg"]

    X_test = test_data[
        ["cosine_similarity"]
    ]

    y_test = test_data["score_avg"]

    regressor = LinearRegression()

    regressor.fit(X_train, y_train)

    predictions = regressor.predict(X_test)

    predictions = np.clip(
        predictions,
        0,
        5
    )

    # 8. Evaluate baseline and calibrated predictions
    print("\n========== TEST RESULTS ==========")

    print_metrics(
        "Simple similarity baseline",
        y_test,
        test_data["baseline_score"]
    )

    print_metrics(
        "Calibrated MiniLM grading model",
        y_test,
        predictions
    )

    # 9. Save predictions
    data["predicted_score"] = np.nan
    data["dataset_split"] = "train"

    data.loc[
        data.index[test_indices],
        "predicted_score"
    ] = predictions

    data.loc[
        data.index[test_indices],
        "dataset_split"
    ] = "test"

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        OUTPUT_DIR
        / "mohler_grading_predictions.csv"
    )

    data.to_csv(
        output_file,
        index=False
    )

    print("\nPredictions saved at:")
    print(output_file)

    print("\n========== EXPERIMENT COMPLETED ==========")


if __name__ == "__main__":
    main()