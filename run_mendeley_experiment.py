import re
import pandas as pd

from pathlib import Path
from evaluation.ocr import read_file_with_ocr


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

STUDENT_DIR = BASE_DIR / "datasets" / "handwritten_answers"

MARKS_FILE = (
    BASE_DIR
    / "datasets"
    / "prepared"
    / "Mendeley"
    / "teacher_marks_prepared.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "datasets"
    / "prepared"
    / "experiments"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TESSERACT_PATH = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

POPPLER_PATH = (
    r"C:\Users\Amitha\OneDrive\Documents\Poppler"
    r"\poppler-26.09.0\Library\bin"
)


# ==========================================
# 2. QUESTION DETECTION
# ==========================================

def detect_questions(text):

    found = set()

    patterns = [
        # Question 21, Question 22, Q21, Q22
        r"(?i)\b(?:Q|Question)\s*[-.:]?\s*(2[1-9]|3[0-5])\b",

        # Numbers followed by punctuation, including commas
        r"(?m)^\s*(2[1-9]|3[0-5])\s*[,.:)]",

        # Numbers followed by marks-related words
        r"(?i)\b(2[1-9]|3[0-5])\s+(?:total|tobal|marks|mark)\b"
    ]

    for pattern in patterns:
        for match in re.finditer(pattern, text):
            found.add("Q" + match.group(1))

    return sorted(
        found,
        key=lambda question: int(question[1:])
    )


# ==========================================
# 3. MAIN EXPERIMENT
# ==========================================

def main():

    print("\n========== MENDELEY EXPERIMENT ==========")

    # Load teacher marks
    print("\nLoading teacher marks...")

    marks_df = pd.read_csv(MARKS_FILE)

    print("Teacher marks records:", len(marks_df))

    # Find student PDFs
    pdf_files = sorted(
        STUDENT_DIR.glob("Student_*.pdf"),
        key=lambda path: int(
            re.search(r"Student_(\d+)", path.stem).group(1)
        )
    )

    print("Student PDFs found:", len(pdf_files))

    results = []

    # Process each student PDF
    for index, pdf_file in enumerate(pdf_files, start=1):

        student_id = pdf_file.stem

        print(
            f"\nProcessing {student_id} "
            f"({index}/{len(pdf_files)})..."
        )

        try:

            # Extract handwritten text using OCR
            text = read_file_with_ocr(
                str(pdf_file),
                poppler_path=POPPLER_PATH,
                tesseract_path=TESSERACT_PATH
            )

            # Detect question numbers
            questions = detect_questions(text)

            # Find corresponding teacher marks row
            mark_row = marks_df[
                marks_df["Student_ID"].astype(str).str.strip()
                == student_id
            ]

            # Count available descriptive question marks (Q21-Q35)
            if mark_row.empty:

                teacher_marks_available = 0

            else:

                teacher_marks_available = sum(
                    pd.notna(mark_row.iloc[0].get(str(q)))
                    for q in range(21, 36)
                )

            # Store results
            results.append({
                "student_id": student_id,
                "ocr_status": "Success",
                "extracted_characters": len(text),
                "detected_questions": len(questions),
                "detected_question_numbers": ", ".join(questions),
                "teacher_marks_available": teacher_marks_available,
                "ocr_text": text
            })

            print("Extracted characters:", len(text))
            print("Detected questions:", len(questions))
            print("Questions:", questions)

            print(
                "Available teacher marks:",
                teacher_marks_available
            )

        except Exception as error:

            print("OCR ERROR:", error)

            results.append({
                "student_id": student_id,
                "ocr_status": "Failed",
                "extracted_characters": 0,
                "detected_questions": 0,
                "detected_question_numbers": "",
                "teacher_marks_available": 0,
                "ocr_text": ""
            })

    # ==========================================
    # 4. EXPERIMENT SUMMARY
    # ==========================================

    results_df = pd.DataFrame(results)

    successful = (
        results_df["ocr_status"] == "Success"
    ).sum()

    failed = (
        results_df["ocr_status"] == "Failed"
    ).sum()

    print("\n========== EXPERIMENT SUMMARY ==========")

    print("Total student PDFs:", len(results_df))
    print("Successful OCR:", successful)
    print("Failed OCR:", failed)

    print(
        "Average extracted characters:",
        round(results_df["extracted_characters"].mean(), 2)
    )

    print(
        "Average detected questions:",
        round(results_df["detected_questions"].mean(), 2)
    )

    print(
        "Average available teacher marks:",
        round(results_df["teacher_marks_available"].mean(), 2)
    )

    # ==========================================
    # 5. SAVE EXPERIMENT RESULTS
    # ==========================================

    output_file = (
        OUTPUT_DIR / "mendeley_ocr_experiment.csv"
    )

    results_df.to_csv(
        output_file,
        index=False
    )

    print("\nResults saved at:")
    print(output_file)

    print("\n========== EXPERIMENT COMPLETED ==========")


if __name__ == "__main__":
    main()