import pandas as pd
from pathlib import Path

# ==========================================
# PROJECT PATH
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

file_path = (
    BASE_DIR
    / "datasets"
    / "grading_datasets"
    / "teacher_marks"
    / "Teacher_manual_marks_Anonymized.csv"
)


# ==========================================
# LOAD DATASET
# ==========================================

print("=" * 70)
print("TEACHER MARKS - RAW VALUE INVESTIGATION")
print("=" * 70)

if not file_path.exists():
    print("\nERROR: Dataset file not found!")
    print("Expected location:", file_path)
    raise SystemExit(1)

df = pd.read_csv(file_path)

print("\nDataset loaded successfully!")

print("\nDataset Shape:")
print(df.shape)


# ==========================================
# 1. ORIGINAL DATA TYPES
# ==========================================

print("\n" + "=" * 70)
print("1. ORIGINAL DATA TYPES")
print("=" * 70)

print(df.dtypes.to_string())


# ==========================================
# 2. RAW VALUES IN QUESTIONS 1-20
# ==========================================

print("\n" + "=" * 70)
print("2. RAW VALUES IN QUESTIONS 1-20")
print("=" * 70)

for column in [str(i) for i in range(1, 21)]:

    if column not in df.columns:
        print(f"\nColumn {column} not found!")
        continue

    print("\n" + "-" * 60)
    print("QUESTION:", column)
    print("-" * 60)

    print("\nFirst 10 raw values:")

    print(
        df[column]
        .head(10)
        .map(repr)
        .to_string(index=False)
    )

    print("\nUnique values and their counts:")

    print(
        df[column]
        .value_counts(dropna=False)
        .head(20)
        .to_string()
    )

    print("\nTotal unique values:")
    print(df[column].nunique(dropna=False))


# ==========================================
# 3. DESCRIPTIVE QUESTIONS 21-35
# ==========================================

print("\n" + "=" * 70)
print("3. DESCRIPTIVE QUESTIONS 21-35")
print("=" * 70)

for column in [str(i) for i in range(21, 36)]:

    if column not in df.columns:
        continue

    print("\n" + "-" * 60)
    print("QUESTION:", column)
    print("-" * 60)

    print("\nRaw values:")

    print(
        df[column]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nNumeric values:")

    numeric_values = pd.to_numeric(
        df[column],
        errors="coerce"
    )

    print(numeric_values.describe())


# ==========================================
# 4. CHECK NC VALUES
# ==========================================

print("\n" + "=" * 70)
print("4. CHECK NC VALUES")
print("=" * 70)

nc_count = 0

for column in df.columns:

    if df[column].dtype == "object":

        count = (
            df[column]
            .astype(str)
            .str.strip()
            .str.upper()
            .eq("NC")
            .sum()
        )

        if count > 0:
            print(f"Column {column}: {count} NC values")
            nc_count += count

print("\nTotal NC values:", nc_count)


# ==========================================
# 5. CHECK MISSING VALUES
# ==========================================

print("\n" + "=" * 70)
print("5. MISSING VALUES")
print("=" * 70)

print(df.isnull().sum().to_string())


# ==========================================
# FINAL MESSAGE
# ==========================================

print("\n" + "=" * 70)
print("INVESTIGATION COMPLETED SUCCESSFULLY!")
print("=" * 70)

print("\nOriginal CSV file was NOT modified.")