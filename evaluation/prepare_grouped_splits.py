from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SOURCE_DIR = PROJECT_ROOT / "datasets" / "prepared" / "ml_training"
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "prepared" / "ml_training_grouped"

FILES = ["train.csv", "validation.csv", "test.csv"]

REQUIRED_COLUMNS = [
    "question_id",
    "answer_key",
    "student_answer",
    "max_marks",
    "teacher_marks"
]


def main():
    print("\nLoading existing dataset splits...")

    frames = []

    for filename in FILES:
        path = SOURCE_DIR / filename

        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

        df = pd.read_csv(path)
        frames.append(df)

        print(f"{filename}: {len(df)} records")

    # Combine existing records; no new answers are created.
    data = pd.concat(frames, ignore_index=True)

    # Check required columns.
    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Remove surrounding whitespace.
    for col in ["question_id", "answer_key", "student_answer"]:
        data[col] = data[col].fillna("").astype(str).str.strip()

    data["max_marks"] = pd.to_numeric(
        data["max_marks"], errors="coerce"
    )

    data["teacher_marks"] = pd.to_numeric(
        data["teacher_marks"], errors="coerce"
    )

    data = data.dropna(
        subset=["max_marks", "teacher_marks"]
    )

    data = data[
        (data["question_id"] != "") &
        (data["answer_key"] != "") &
        (data["student_answer"] != "") &
        (data["max_marks"] > 0) &
        (data["teacher_marks"] >= 0) &
        (data["teacher_marks"] <= data["max_marks"])
    ].copy()

    print(f"\nCombined valid records: {len(data)}")

    # Check whether identical answer pairs have conflicting labels.
    pair_columns = [
        "question_id",
        "answer_key",
        "student_answer"
    ]

    conflicts = (
        data.groupby(pair_columns)["teacher_marks"]
        .nunique()
    )

    conflicts = conflicts[conflicts > 1]

    if len(conflicts) > 0:
        print("\nERROR: Conflicting teacher marks found.")
        print(conflicts.head(10))
        raise ValueError(
            "Resolve conflicting labels before training."
        )

    # Remove repeated copies of identical answer pairs.
    data = data.drop_duplicates(
        subset=pair_columns,
        keep="first"
    ).reset_index(drop=True)

    print(f"Records after duplicate removal: {len(data)}")
    print(f"Unique questions: {data['question_id'].nunique()}")

    # First split: 80% development, 20% final test.
    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    development_idx, test_idx = next(
        first_split.split(
            data,
            groups=data["question_id"]
        )
    )

    development = data.iloc[development_idx].copy()
    test = data.iloc[test_idx].copy()

    # Second split: 75% train, 25% validation
    # of the development portion.
    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=42
    )

    train_idx, validation_idx = next(
        second_split.split(
            development,
            groups=development["question_id"]
        )
    )

    train = development.iloc[train_idx].copy()
    validation = development.iloc[validation_idx].copy()

    # Verify that question groups are completely separate.
    train_questions = set(train["question_id"])
    validation_questions = set(validation["question_id"])
    test_questions = set(test["question_id"])

    assert train_questions.isdisjoint(validation_questions)
    assert train_questions.isdisjoint(test_questions)
    assert validation_questions.isdisjoint(test_questions)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train.to_csv(OUTPUT_DIR / "train.csv", index=False)
    validation.to_csv(OUTPUT_DIR / "validation.csv", index=False)
    test.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print("\n========== GROUPED DATASET SUMMARY ==========")

    for name, split in [
        ("TRAIN", train),
        ("VALIDATION", validation),
        ("TEST", test)
    ]:
        print(
            f"{name}: {len(split)} records | "
            f"{split['question_id'].nunique()} questions"
        )

    print("\nQuestion overlap checks:")
    print("Train / Validation:", len(
        train_questions & validation_questions
    ))
    print("Train / Test:", len(
        train_questions & test_questions
    ))
    print("Validation / Test:", len(
        validation_questions & test_questions
    ))

    print(f"\nCorrected splits saved in:\n{OUTPUT_DIR}")
    print("\nPreparation completed successfully.")


if __name__ == "__main__":
    main()