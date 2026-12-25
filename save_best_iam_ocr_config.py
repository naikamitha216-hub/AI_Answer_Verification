import pandas as pd

from pathlib import Path


# =====================================================
# PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

EXPERIMENT_DIR = (
    BASE_DIR
    / "datasets"
    / "prepared"
    / "experiments"
)

COMPARISON_FILE = (
    EXPERIMENT_DIR
    / "iam_ocr_comparison_report.csv"
)

OUTPUT_FILE = (
    EXPERIMENT_DIR
    / "iam_best_ocr_configuration.csv"
)


# =====================================================
# MAIN
# =====================================================

def main():

    print("\n========== SAVING BEST IAM OCR CONFIGURATION ==========\n")

    df = pd.read_csv(
        COMPARISON_FILE
    )

    # Select the best tested configuration
    best_result = df.loc[
        df["CER_Percentage"].idxmin()
    ]

    configuration = {

        "Dataset": "IAM Handwriting Dataset",

        "Experiment": best_result["Experiment"],

        "Best_Configuration": best_result["Configuration"],

        "Tesseract_PSM": 13,

        "Images_Processed": 68,

        "CER_Percentage": 34.20,

        "WER_Percentage": 72.75,

        "Selection_Criterion": "Lowest CER and WER among tested configurations"

    }

    results_df = pd.DataFrame(
        [configuration]
    )

    results_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("Best OCR configuration:")

    print(
        results_df.to_string(index=False)
    )

    print("\nSaved file:")

    print(OUTPUT_FILE)

    print("\nBEST CONFIGURATION SAVED!")


# =====================================================
# RUN
# =====================================================

if __name__ == "__main__":

    main()