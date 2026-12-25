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

print("=" * 70)
print("NON-NUMERIC TEACHER MARKS INVESTIGATION")
print("=" * 70)

for number in range(21, 36):

    column = str(number)

    numeric_values = pd.to_numeric(
        df[column],
        errors="coerce"
    )

    non_numeric = df[
        numeric_values.isna() & df[column].notna()
    ]

    print(f"\nQUESTION {number}")

    if non_numeric.empty:
        print("No non-numeric entries.")
    else:
        print(
            non_numeric[
                ["Student_ID", "Student_Name", column]
            ].to_string(index=False)
        )

print("\n" + "=" * 70)
print("INVESTIGATION COMPLETED")
print("Original CSV was NOT modified.")
print("=" * 70)