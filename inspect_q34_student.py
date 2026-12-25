import pandas as pd
from pathlib import Path

# Dataset path
BASE_DIR = Path(__file__).resolve().parent

file_path = (
    BASE_DIR
    / "datasets"
    / "grading_datasets"
    / "teacher_marks"
    / "Teacher_manual_marks_Anonymized.csv"
)

# Load dataset
df = pd.read_csv(file_path)

print("=" * 70)
print("Q34 UNUSUAL MARK INVESTIGATION")
print("=" * 70)

# Find Student_11
student = df[df["Student_ID"].astype(str) == "Student_11"]

if student.empty:
    print("Student_11 not found!")
else:
    print("\nCOMPLETE STUDENT RECORD:")
    print(student.to_string(index=False))

    print("\n" + "=" * 70)
    print("IMPORTANT DETAILS")
    print("=" * 70)

    for column in ["Student_ID", "Student_Name", "MCQ mark",
                   "2 marks", "total", "34"]:

        if column in student.columns:
            print(f"{column}: {student.iloc[0][column]}")

    # Calculate descriptive marks Q21-Q35
    question_columns = [
        str(i) for i in range(21, 36)
        if str(i) in df.columns
    ]

    descriptive_marks = student[question_columns].iloc[0]

    numeric_marks = pd.to_numeric(
        descriptive_marks,
        errors="coerce"
    )

    print("\nDescriptive question marks (Q21-Q35):")
    print(descriptive_marks.to_string())

    print("\nSum of available numeric descriptive marks:")
    print(numeric_marks.sum())

print("\n" + "=" * 70)
print("INVESTIGATION COMPLETED")
print("Original CSV was NOT modified.")
print("=" * 70)