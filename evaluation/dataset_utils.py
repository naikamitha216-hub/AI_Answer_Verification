import pandas as pd
from pathlib import Path

REQUIRED_COLUMNS = [
    "question_id",
    "answer_key",
    "student_answer",
    "max_marks",
    "teacher_marks"
]


def load_and_validate_dataset(csv_path):
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df.empty:
        raise ValueError("Dataset has no training records.")

    if "subject" not in df.columns:
        df["subject"] = "Unspecified"

    for col in [
        "question_id",
        "subject",
        "answer_key",
        "student_answer"
    ]:
        df[col] = df[col].fillna("").astype(str).str.strip()

    df["max_marks"] = pd.to_numeric(
        df["max_marks"], errors="coerce"
    )

    df["teacher_marks"] = pd.to_numeric(
        df["teacher_marks"], errors="coerce"
    )

    df = df.dropna(
        subset=["max_marks", "teacher_marks"]
    )

    df = df[
        (df["question_id"] != "") &
        (df["answer_key"] != "") &
        (df["student_answer"] != "") &
        (df["max_marks"] > 0) &
        (df["teacher_marks"] >= 0) &
        (df["teacher_marks"] <= df["max_marks"])
    ].copy()

    if df.empty:
        raise ValueError("No valid training records remain.")

    df["normalized_teacher_marks"] = (
        df["teacher_marks"] / df["max_marks"]
    )

    return df.reset_index(drop=True)


def print_dataset_summary(df):
    print("\n===== DATASET SUMMARY =====")
    print("Total answers:", len(df))
    print("Unique questions:", df["question_id"].nunique())
    print("Subjects:", df["subject"].nunique())

    print("\nAnswers by subject:")
    print(df["subject"].value_counts().to_string())