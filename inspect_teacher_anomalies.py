import pandas as pd
from pathlib import Path

# Dataset location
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
print("TEACHER MARKS - ANOMALY INVESTIGATION")
print("=" * 70)


# ==========================================
# 1. INVESTIGATE Q34 MARKS GREATER THAN 2
# ==========================================

print("\n1. QUESTION 34 - MARKS GREATER THAN 2")

q34 = pd.to_numeric(df["34"], errors="coerce")

result_q34 = df.loc[
    q34 > 2,
    ["Student_ID", "Student_Name", "34"]
]

if result_q34.empty:
    print("No marks greater than 2 found.")
else:
    print(result_q34.to_string(index=False))


# ==========================================
# 2. INVESTIGATE NC IN Q30
# ==========================================

print("\n2. QUESTION 30 - NC VALUES")

q30 = (
    df["30"]
    .astype("string")
    .str.strip()
    .str.upper()
)

result_q30 = df.loc[
    q30 == "NC",
    ["Student_ID", "Student_Name", "30"]
]

if result_q30.empty:
    print("No NC values found.")
else:
    print(result_q30.to_string(index=False))


# ==========================================
# 3. INVESTIGATE NM IN Q32
# ==========================================

print("\n3. QUESTION 32 - NM VALUES")

q32 = (
    df["32"]
    .astype("string")
    .str.strip()
    .str.upper()
)

result_q32 = df.loc[
    q32 == "NM",
    ["Student_ID", "Student_Name", "32"]
]

if result_q32.empty:
    print("No NM values found.")
else:
    print(result_q32.to_string(index=False))


# ==========================================
# 4. DISPLAY ALL RAW VALUES IN Q30, Q32, Q34
# ==========================================

print("\n4. COMPLETE VALUE COUNTS")

for column in ["30", "32", "34"]:

    print("\nQuestion:", column)

    print(
        df[column]
        .value_counts(dropna=False)
        .to_string()
    )


# ==========================================
# FINAL MESSAGE
# ==========================================

print("\n" + "=" * 70)
print("ANOMALY INVESTIGATION COMPLETED")
print("Original CSV file was NOT modified.")
print("=" * 70)