import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

file_path = (
    BASE_DIR
    / "datasets"
    / "grading_datasets"
    / "teacher_marks"
    / "Teacher_manual_marks_Anonymized.csv"
)

df = pd.read_csv(file_path)

student = df[
    df["Student_ID"].astype(str) == "Student_12"
]

print("=" * 70)
print("STUDENT 12 TOTAL MARKS INVESTIGATION")
print("=" * 70)

if student.empty:
    print("Student_12 not found!")

else:
    row = student.iloc[0]

    print("\nSTUDENT DETAILS")
    print("Student ID:", row["Student_ID"])
    print("Student Name:", row["Student_Name"])
    print("MCQ Marks:", row["MCQ mark"])
    print("Recorded Total:", row["total"])

    print("\nDESCRIPTIVE MARKS Q21-Q35")

    descriptive_columns = [
        str(i) for i in range(21, 36)
    ]

    descriptive = row[descriptive_columns]

    for question, mark in descriptive.items():
        print(f"Q{question}: {mark!r}")

    print("\nNUMERIC MARK CALCULATION")

    numeric_marks = pd.to_numeric(
        descriptive,
        errors="coerce"
    )

    print("Available numeric marks:", numeric_marks.sum())
    print("Missing or non-numeric entries:",
          numeric_marks.isna().sum())

    calculated_total = (
        pd.to_numeric(row["MCQ mark"], errors="coerce")
        + numeric_marks.sum()
    )

    print("\nCalculated total:", calculated_total)
    print("Recorded total:", row["total"])

    print("\nDifference:",
          row["total"] - calculated_total)

print("\n" + "=" * 70)
print("INVESTIGATION COMPLETED")
print("Original CSV was NOT modified.")
print("=" * 70)