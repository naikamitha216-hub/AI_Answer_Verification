import pandas as pd
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer

from evaluation.preprocessing import clean_text


# Project paths
BASE_DIR = Path(__file__).resolve().parent

INPUT_FILES = [
    BASE_DIR / "datasets" / "prepared" / "cw2_train.csv",
    BASE_DIR / "datasets" / "prepared" / "cw2_dev.csv"
]

OUTPUT_DIR = BASE_DIR / "datasets" / "prepared" / "experiments"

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


def main():

    print("\n========== CW2 SEMANTIC EXPERIMENT ==========")

    # Load datasets
    frames = []

    for file in INPUT_FILES:

        df = pd.read_csv(file)

        print(f"\nLoaded: {file.name}")
        print("Records:", len(df))

        frames.append(df)

    data = pd.concat(
        frames,
        ignore_index=True
    )

    # Clean text
    data["Sent1"] = data["Sent1"].apply(clean_text)
    data["Sent2"] = data["Sent2"].apply(clean_text)

    data["SimScore"] = pd.to_numeric(
        data["SimScore"],
        errors="coerce"
    )

    # Remove invalid records for this experiment only
    data = data.dropna(
        subset=["SimScore"]
    )

    data = data[
        (data["Sent1"] != "")
        & (data["Sent2"] != "")
        & (data["SimScore"].between(0, 1))
    ].copy()

    print("\nTotal valid sentence pairs:", len(data))

    # Load existing semantic model
    print("\nLoading MiniLM model...")

    model = SentenceTransformer(MODEL_NAME)

    predictions = []

    batch_size = 128

    # Process sentence pairs in batches
    for start in range(0, len(data), batch_size):

        batch = data.iloc[
            start:start + batch_size
        ]

        sentences1 = batch["Sent1"].tolist()
        sentences2 = batch["Sent2"].tolist()

        embeddings1 = model.encode(
            sentences1,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        embeddings2 = model.encode(
            sentences2,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        # Cosine similarity using normalized embeddings
        similarities = np.sum(
            embeddings1 * embeddings2,
            axis=1
        )

        predictions.extend(similarities)

        completed = min(
            start + batch_size,
            len(data)
        )

        if completed % 1000 < batch_size:
            print(f"Processed: {completed}/{len(data)}")

    # Store predictions
    data["predicted_cosine"] = predictions

    # Convert cosine similarity from [-1, 1] to [0, 1]
    data["predicted_similarity"] = (
        data["predicted_cosine"] + 1
    ) / 2

    # Evaluate both score representations
    actual = data["SimScore"].to_numpy()

    raw_metrics = calculate_metrics(
        actual,
        data["predicted_cosine"]
    )

    scaled_metrics = calculate_metrics(
        actual,
        data["predicted_similarity"]
    )

    print("\n========== EXPERIMENT RESULTS ==========")

    print("\nRaw cosine similarity:")

    print("MAE:", round(raw_metrics[0], 4))
    print("RMSE:", round(raw_metrics[1], 4))
    print("Pearson:", round(raw_metrics[2], 4))
    print("Spearman:", round(raw_metrics[3], 4))

    print("\nRescaled similarity:")

    print("MAE:", round(scaled_metrics[0], 4))
    print("RMSE:", round(scaled_metrics[1], 4))
    print("Pearson:", round(scaled_metrics[2], 4))
    print("Spearman:", round(scaled_metrics[3], 4))

    # Save predictions
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        OUTPUT_DIR / "cw2_semantic_predictions.csv"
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