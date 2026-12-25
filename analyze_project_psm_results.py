import os
import re
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

EXPERIMENT_DIR = os.path.join(
    BASE_DIR,
    "datasets",
    "prepared",
    "experiments"
)

PSM_VALUES = [4, 6, 11, 13]


# ============================================================
# ANALYZE OCR TEXT
# ============================================================

def analyze_text(text, psm):

    characters = len(text)

    words = re.findall(r"\b\w+\b", text)

    question_matches = re.findall(
        r"\bQ\s*\d+\s*[.)]?",
        text,
        flags=re.IGNORECASE
    )

    teacher_mark_matches = re.findall(
        r"Teacher\s*Marks?\s*:\s*\d+\s*/\s*\d+",
        text,
        flags=re.IGNORECASE
    )

    meaningful_text = bool(
        re.search(r"[A-Za-z]{3,}", text)
    )

    return {
        "PSM": psm,
        "Characters": characters,
        "Words": len(words),
        "Detected_Questions": len(question_matches),
        "Teacher_Marks_Detected": len(teacher_mark_matches),
        "Meaningful_Text": meaningful_text
    }


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("\n========== OCR RESULT ANALYSIS ==========\n")

    results = []

    for psm in PSM_VALUES:

        file_name = f"project_psm_{psm}_comparison.txt"

        file_path = os.path.join(
            EXPERIMENT_DIR,
            file_name
        )

        if not os.path.exists(file_path):

            print(f"Missing file: {file_name}")

            continue

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            text = file.read()

        result = analyze_text(text, psm)

        results.append(result)

        print(f"\nPSM {psm}")

        print(f"Characters: {result['Characters']}")

        print(f"Words: {result['Words']}")

        print(
            f"Detected Questions: "
            f"{result['Detected_Questions']}"
        )

        print(
            f"Teacher Marks Detected: "
            f"{result['Teacher_Marks_Detected']}"
        )

        print(
            f"Meaningful Text: "
            f"{result['Meaningful_Text']}"
        )


    # ========================================================
    # SAVE CSV
    # ========================================================

    if results:

        df = pd.DataFrame(results)

        output_file = os.path.join(
            EXPERIMENT_DIR,
            "project_psm_automatic_comparison.csv"
        )

        df.to_csv(
            output_file,
            index=False
        )

        print("\n========== COMPARISON TABLE ==========\n")

        print(df.to_string(index=False))

        print("\nSaved to:")

        print(output_file)

        print("\nEXPERIMENT COMPLETED!")