import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "datasets" / "grading_datasets" / "ASAG2024"
OUTPUT_DIR = BASE_DIR / "datasets" / "prepared" / "ASAG2024"

FILES = ["train.csv", "validation.csv", "test.csv"]

TEXT_COLUMNS = [
    "question",
    "provided_answer",
    "reference_answer"
]


def prepare_file(filename):

    input_file = INPUT_DIR / filename
    output_file = OUTPUT_DIR / filename

    df = pd.read_csv(input_file)

    print(f"\n========== {filename} ==========")
    print("Original shape:", df.shape)

    # Preserve original columns and grading information
    df = df.copy()

    # Clean text without converting missing answers into fake answers
    for column in TEXT_COLUMNS:
        df[column] = (
            df[column]
            .fillna("")
            .astype(str)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

    # Add flags to identify incomplete records
    df["missing_question"] = df["question"].eq("")
    df["missing_student_answer"] = df["provided_answer"].eq("")
    df["missing_reference_answer"] = df["reference_answer"].eq("")

    # Save all records; do not discard incomplete rows
    df.to_csv(output_file, index=False)

    print("Prepared shape:", df.shape)
    print("Missing questions:", df["missing_question"].sum())
    print("Missing student answers:", df["missing_student_answer"].sum())
    print("Missing reference answers:", df["missing_reference_answer"].sum())
    print("Saved:", output_file)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for filename in FILES:
        prepare_file(filename)

    print("\nASAG2024 PREPARATION COMPLETED!")


if __name__ == "__main__":
    main()