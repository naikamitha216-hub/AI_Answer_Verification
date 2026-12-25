import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "datasets"
    / "grading_datasets"
    / "teacher_marks"
    / "Teacher_manual_marks_Anonymized.csv"
)

OUTPUT_DIR = BASE_DIR / "datasets" / "prepared" / "Mendeley"
OUTPUT_FILE = OUTPUT_DIR / "teacher_marks_prepared.csv"


def main():

    print("========== TEACHER MARKS PREPARATION ==========")

    df = pd.read_csv(INPUT_FILE)

    print("\nOriginal shape:", df.shape)

    # Keep original data unchanged
    df = df.copy()

    # Identify descriptive question columns
    question_columns = [
        str(i) for i in range(21, 36)
    ]

    # Convert descriptive marks to numeric.
    # NC, NM and other non-numeric values become missing,
    # not zero.
    for column in question_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Create flags for missing descriptive marks
    for column in question_columns:
        df[f"{column}_missing"] = df[column].isna()

    # Save prepared dataset
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nPrepared shape:", df.shape)

    print("\nMissing descriptive marks:")
    print(df[question_columns].isna().sum())

    print("\nPrepared file saved:")
    print(OUTPUT_FILE)

    print("\nTeacher marks preparation completed!")


if __name__ == "__main__":
    main()