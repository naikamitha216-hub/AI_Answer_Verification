import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "datasets"
    / "grading_datasets"
    / "Mohler"
    / "mohler_dataset_edited.csv"
)

OUTPUT_DIR = BASE_DIR / "datasets" / "prepared"
OUTPUT_FILE = OUTPUT_DIR / "mohler_prepared.csv"


def main():

    print("========== MOHLER DATASET PREPARATION ==========")

    # Load original dataset
    df = pd.read_csv(INPUT_FILE)

    print("\nOriginal dataset shape:", df.shape)

    # Select useful columns
    required_columns = [
        "id",
        "question",
        "desired_answer",
        "student_answer",
        "score_me",
        "score_other",
        "score_avg"
    ]

    df = df[required_columns].copy()

    # Clean text fields
    text_columns = [
        "question",
        "desired_answer",
        "student_answer"
    ]

    for column in text_columns:
        df[column] = (
            df[column]
            .fillna("")
            .astype(str)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

    # Convert marks into numeric values
    score_columns = [
        "score_me",
        "score_other",
        "score_avg"
    ]

    for column in score_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Remove records missing essential information
    df = df[
        (df["question"] != "")
        & (df["desired_answer"] != "")
        & (df["student_answer"] != "")
        & (df["score_avg"].notna())
    ].copy()

    # Check score range
    invalid_scores = df[
        (df["score_avg"] < 0)
        | (df["score_avg"] > 5)
    ]

    # Create output folder
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save prepared dataset
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nPrepared dataset shape:", df.shape)
    print("Missing values:\n", df.isnull().sum())

    print("\nInvalid score records:", len(invalid_scores))
    print("Duplicate records retained:", df.duplicated().sum())

    print("\nPrepared dataset saved at:")
    print(OUTPUT_FILE)

    print("\n========== PREPARATION COMPLETED ==========")


if __name__ == "__main__":
    main()