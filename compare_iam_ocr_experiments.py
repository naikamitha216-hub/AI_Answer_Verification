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

PREPROCESSING_FILE = (
    EXPERIMENT_DIR
    / "iam_preprocessing_experiment.csv"
)

PSM_FILE = (
    EXPERIMENT_DIR
    / "iam_psm_experiment.csv"
)

BASELINE_FILE = (
    EXPERIMENT_DIR
    / "iam_ocr_performance.csv"
)

OUTPUT_FILE = (
    EXPERIMENT_DIR
    / "iam_ocr_comparison_report.csv"
)


# =====================================================
# MAIN
# =====================================================

def main():

    print("\n========== IAM OCR EXPERIMENT COMPARISON ==========\n")

    preprocessing_df = pd.read_csv(
        PREPROCESSING_FILE
    )

    psm_df = pd.read_csv(
        PSM_FILE
    )

    baseline_df = pd.read_csv(
        BASELINE_FILE
    )

    all_results = []

    # =================================================
    # BASELINE
    # =================================================

    baseline_cer = 49.92
    baseline_wer = 85.58

    all_results.append({

        "Experiment": "Original Baseline",

        "Configuration": "Original OCR",

        "Images_Processed": 83,

        "CER_Percentage": baseline_cer,

        "WER_Percentage": baseline_wer

    })

    # =================================================
    # PREPROCESSING RESULTS
    # =================================================

    for _, row in preprocessing_df.iterrows():

        all_results.append({

            "Experiment": "Preprocessing",

            "Configuration": row["Preprocessing"],

            "Images_Processed": row["Images_Processed"],

            "CER_Percentage": row["CER_Percentage"],

            "WER_Percentage": row["WER_Percentage"]

        })

    # =================================================
    # PSM RESULTS
    # =================================================

    for _, row in psm_df.iterrows():

        all_results.append({

            "Experiment": "Tesseract PSM",

            "Configuration": f"PSM {int(row['PSM_Mode'])}",

            "Images_Processed": row["Images_Processed"],

            "CER_Percentage": row["CER_Percentage"],

            "WER_Percentage": row["WER_Percentage"]

        })

    # =================================================
    # COMPARISON TABLE
    # =================================================

    results_df = pd.DataFrame(
        all_results
    )

    results_df = results_df.sort_values(
        "CER_Percentage"
    )

    results_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        results_df.round(2).to_string(index=False)
    )

    # =================================================
    # BEST CONFIGURATION
    # =================================================

    best_cer = results_df.loc[
        results_df["CER_Percentage"].idxmin()
    ]

    best_wer = results_df.loc[
        results_df["WER_Percentage"].idxmin()
    ]

    print("\n========== BEST CONFIGURATIONS ==========\n")

    print(
        "Best CER configuration:",
        best_cer["Experiment"],
        "-",
        best_cer["Configuration"],
        "-",
        round(best_cer["CER_Percentage"], 2),
        "%"
    )

    print(
        "Best WER configuration:",
        best_wer["Experiment"],
        "-",
        best_wer["Configuration"],
        "-",
        round(best_wer["WER_Percentage"], 2),
        "%"
    )

    print("\nSaved report:")

    print(OUTPUT_FILE)

    print("\nCOMPARISON COMPLETED!")


# =====================================================
# RUN
# =====================================================

if __name__ == "__main__":

    main()