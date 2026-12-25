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
print("TEACHER TOTAL MARKS CONSISTENCY CHECK")
print("=" * 70)

results = []

for _, row in df.iterrows():

    mcq = pd.to_numeric(row["MCQ mark"], errors="coerce")
    total = pd.to_numeric(row["total"], errors="coerce")

    descriptive_columns = [str(i) for i in range(21, 36)]

    descriptive = pd.to_numeric(
        row[descriptive_columns],
        errors="coerce"
    )

    calculated_descriptive = descriptive.sum(min_count=1)

    if pd.isna(mcq) or pd.isna(total) or pd.isna(calculated_descriptive):
        status = "INCOMPLETE"
        calculated_total = None
        difference = None
    else:
        calculated_total = mcq + calculated_descriptive
        difference = total - calculated_total

        status = (
            "MATCH"
            if abs(difference) < 0.01
            else "MISMATCH"
        )

    results.append({
        "Student_ID": row["Student_ID"],
        "Recorded_Total": total,
        "MCQ_Marks": mcq,
        "Descriptive_Marks": calculated_descriptive,
        "Calculated_Total": calculated_total,
        "Difference": difference,
        "Status": status
    })

result_df = pd.DataFrame(results)

print("\nINDIVIDUAL STUDENT RESULTS:\n")
print(result_df.to_string(index=False))

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)

print("\nTotal students:", len(result_df))
print("\nStatus counts:")
print(result_df["Status"].value_counts().to_string())

print("\nMismatched students:")

mismatches = result_df[
    result_df["Status"] == "MISMATCH"
]

if mismatches.empty:
    print("No mismatches found.")
else:
    print(mismatches.to_string(index=False))

print("\nIncomplete records:")

incomplete = result_df[
    result_df["Status"] == "INCOMPLETE"
]

if incomplete.empty:
    print("No incomplete records found.")
else:
    print(incomplete.to_string(index=False))

print("\n" + "=" * 70)
print("CHECK COMPLETED")
print("Original CSV was NOT modified.")
print("=" * 70)