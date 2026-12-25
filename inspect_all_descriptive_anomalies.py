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
print("DESCRIPTIVE MARKS ANOMALY INVESTIGATION")
print("=" * 70)

for number in range(21, 36):

    column = str(number)

    marks = pd.to_numeric(df[column], errors="coerce")

    # Identify marks greater than 2
    anomalies = df.loc[
        marks > 2,
        ["Student_ID", "Student_Name", column]
    ]

    print(f"\nQUESTION {number}")

    if anomalies.empty:
        print("No marks greater than 2.")
    else:
        print("Marks greater than 2:")
        print(anomalies.to_string(index=False))

    print("Maximum numeric mark:", marks.max())

print("\n" + "=" * 70)
print("INVESTIGATION COMPLETED")
print("Original CSV was NOT modified.")
print("=" * 70)