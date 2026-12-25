import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

DATASETS_DIR = BASE_DIR / "datasets"

# Dataset files
DATASET_FILES = {
    "Mohler": DATASETS_DIR / "grading_datasets" / "Mohler" / "mohler_dataset_edited.csv",

    "ASAG2024 Train": DATASETS_DIR / "grading_datasets" / "ASAG2024" / "train.csv",
    "ASAG2024 Validation": DATASETS_DIR / "grading_datasets" / "ASAG2024" / "validation.csv",
    "ASAG2024 Test": DATASETS_DIR / "grading_datasets" / "ASAG2024" / "test.csv",

    "Teacher Marks": DATASETS_DIR / "grading_datasets" / "teacher_marks" / "Teacher_manual_marks_Anonymized.csv",

    "CW2 Train": DATASETS_DIR / "semantic_similarity" / "cw2_train.csv",
    "CW2 Dev": DATASETS_DIR / "semantic_similarity" / "cw2_dev.csv",
}


def analyse_dataset(name, file_path):

    print("\n" + "=" * 70)
    print(f"DATASET: {name}")
    print("=" * 70)

    if not file_path.exists():
        print("ERROR: File not found:", file_path)
        return

    try:
        df = pd.read_csv(file_path)

        print("\nFile:")
        print(file_path)

        print("\nShape:")
        print(df.shape)

        print("\nColumns:")
        print(df.columns.tolist())

        print("\nData Types:")
        print(df.dtypes)

        print("\nMissing Values:")
        print(df.isnull().sum())

        print("\nDuplicate Rows:")
        print(df.duplicated().sum())

        print("\nFirst 5 Rows:")
        print(df.head())

        print("\nNumeric Statistics:")
        print(df.describe())

    except Exception as e:
        print("ERROR:", e)


def main():

    print("\nDATASET VALIDATION AND ANALYSIS")
    print("=" * 70)

    for name, file_path in DATASET_FILES.items():
        analyse_dataset(name, file_path)

    # Examine Mendeley handwritten and corrected PDFs
    handwritten_dir = DATASETS_DIR / "handwritten_answers"
    corrected_dir = DATASETS_DIR / "corrected_answers"

    handwritten_files = list(handwritten_dir.glob("*.pdf"))
    corrected_files = list(corrected_dir.glob("*.pdf"))

    print("\n" + "=" * 70)
    print("MENDELEY EXAMINATION PAPER FILE VALIDATION")
    print("=" * 70)

    print("Handwritten student PDFs:", len(handwritten_files))
    print("Corrected student PDFs:", len(corrected_files))

    missing_corrected = []

    for student_file in handwritten_files:
        corrected_file = corrected_dir / student_file.name

        if not corrected_file.exists():
            missing_corrected.append(student_file.name)

    print("\nStudent papers without matching corrected papers:")

    if missing_corrected:
        print(missing_corrected)
    else:
        print("None")

    print("\nDataset analysis completed.")
def investigate_mohler_duplicates():

    file_path = (
        BASE_DIR
        / "datasets"
        / "grading_datasets"
        / "Mohler"
        / "mohler_dataset_edited.csv"
    )

    print("\n" + "=" * 70)
    print("MOHLER DUPLICATE INVESTIGATION")
    print("=" * 70)

    df = pd.read_csv(file_path)

    # Identify exact duplicate rows
    exact_duplicates = df[df.duplicated(keep=False)]

    print("\nExact duplicate rows (including original occurrences):")
    print(len(exact_duplicates))

    print("\nExact duplicate groups:")
    print(
        exact_duplicates.sort_values(
            by=df.columns.tolist()
        ).to_string(index=False)
    )

    # Check duplicates using answer-related columns
    answer_columns = [
        "question",
        "desired_answer",
        "student_answer",
        "score_me",
        "score_other",
        "score_avg",
    ]

    answer_duplicates = df[
        df.duplicated(subset=answer_columns, keep=False)
    ]

    print("\nDuplicate records based on answer-related columns:")
    print(len(answer_duplicates))

    print("\nAnswer-related duplicate records:")
    print(answer_duplicates.to_string(index=False))

def investigate_asag_missing_data():

    asag_dir = (
        BASE_DIR
        / "datasets"
        / "grading_datasets"
        / "ASAG2024"
    )

    files = {
        "Train": asag_dir / "train.csv",
        "Validation": asag_dir / "validation.csv",
        "Test": asag_dir / "test.csv",
    }

    print("\n" + "=" * 70)
    print("ASAG2024 MISSING DATA INVESTIGATION")
    print("=" * 70)

    for name, file_path in files.items():

        df = pd.read_csv(file_path)

        print("\n" + "-" * 70)
        print(f"{name} DATASET")
        print("-" * 70)

        missing_question = df["question"].isnull()
        missing_answer = df["provided_answer"].isnull()

        print("Total records:", len(df))
        print("Missing questions:", missing_question.sum())
        print("Missing student answers:", missing_answer.sum())

        print("\nRecords with missing questions:")

        print(
            df.loc[
                missing_question,
                ["question", "provided_answer", "reference_answer", "grade"]
            ].to_string(index=False)
        )

        print("\nRecords with missing student answers:")

        print(
            df.loc[
                missing_answer,
                ["question", "provided_answer", "reference_answer", "grade"]
            ].to_string(index=False)
        )

def investigate_asag_duplicates_and_grades():

    asag_dir = (
        BASE_DIR
        / "datasets"
        / "grading_datasets"
        / "ASAG2024"
    )

    files = {
        "Train": asag_dir / "train.csv",
        "Validation": asag_dir / "validation.csv",
        "Test": asag_dir / "test.csv",
    }

    print("\n" + "=" * 70)
    print("ASAG2024 DUPLICATE AND GRADE INVESTIGATION")
    print("=" * 70)

    for name, file_path in files.items():

        df = pd.read_csv(file_path)

        print("\n" + "-" * 70)
        print(f"{name} DATASET")
        print("-" * 70)

        print("Total records:", len(df))

        # Duplicate records
        print("\nExact duplicate rows:", df.duplicated().sum())

        # Grade distribution
        print("\nGrade distribution:")
        print(df["grade"].value_counts().sort_index().to_string())

        # Grade statistics
        print("\nGrade statistics:")
        print(df["grade"].describe())

        # Normalized grade statistics, if available
        if "normalized_grade" in df.columns:

            print("\nNormalized grade statistics:")
            print(df["normalized_grade"].describe())

        # Data source distribution
        if "data_source" in df.columns:

            print("\nData source distribution:")
            print(df["data_source"].value_counts().to_string())

def investigate_teacher_marks():

    file_path = (
        BASE_DIR
        / "datasets"
        / "grading_datasets"
        / "teacher_marks"
        / "Teacher_manual_marks_Anonymized.csv"
    )

    print("\n" + "=" * 70)
    print("TEACHER MARKS DATASET INVESTIGATION")
    print("=" * 70)

    if not file_path.exists():
        print("File not found:", file_path)
        return

    df = pd.read_csv(file_path)

    print("\nDataset Shape:")
    print(df.shape)

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nMissing Values:")
    print(df.isnull().sum().to_string())

    print("\nNC Values:")
    print(
        df.astype(str)
        .apply(lambda column: column.str.upper().str.strip() == "NC")
        .sum()
        .to_string()
    )

    print("\nQuestion Columns:")

    question_columns = [
        column for column in df.columns
        if str(column).isdigit()
        and 1 <= int(column) <= 35
    ]

    print(question_columns)

    print("\nQuestion Mark Statistics:")

    for column in question_columns:

        numeric_marks = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        print(f"\n{column}")
        print("Valid numeric marks:", numeric_marks.count())
        print("Missing or non-numeric:", numeric_marks.isna().sum())

        if numeric_marks.notna().any():
            print(numeric_marks.describe())


if __name__ == "__main__":
    main()
    investigate_mohler_duplicates()
    investigate_asag_missing_data()
    investigate_asag_duplicates_and_grades()
    investigate_teacher_marks()
