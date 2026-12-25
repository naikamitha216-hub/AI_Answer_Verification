import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "datasets" / "semantic_similarity"
OUTPUT_DIR = BASE_DIR / "datasets" / "prepared"

FILES = ["cw2_train.csv", "cw2_dev.csv"]


def prepare_file(filename):

    input_file = INPUT_DIR / filename
    output_file = OUTPUT_DIR / filename

    df = pd.read_csv(input_file)

    print(f"\n========== {filename} ==========")
    print("Original shape:", df.shape)

    # Keep only useful columns
    df = df[["Sent1", "Sent2", "SimScore"]].copy()

    # Clean sentence text
    for column in ["Sent1", "Sent2"]:
        df[column] = (
            df[column]
            .fillna("")
            .astype(str)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

    # Convert similarity scores to numeric
    df["SimScore"] = pd.to_numeric(
        df["SimScore"],
        errors="coerce"
    )

    # Identify incomplete or invalid records
    df["missing_sentence"] = (
        df["Sent1"].eq("") | df["Sent2"].eq("")
    )

    df["invalid_score"] = (
        df["SimScore"].isna()
        | ~df["SimScore"].between(0, 1)
    )

    # Preserve all records
    df.to_csv(output_file, index=False)

    print("Prepared shape:", df.shape)
    print("Missing sentence records:", df["missing_sentence"].sum())
    print("Invalid similarity scores:", df["invalid_score"].sum())
    print("Saved:", output_file)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for filename in FILES:
        prepare_file(filename)

    print("\nCW2 PREPARATION COMPLETED!")


if __name__ == "__main__":
    main()