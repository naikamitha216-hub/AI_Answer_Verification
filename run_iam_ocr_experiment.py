import pandas as pd
import pytesseract

from pathlib import Path
from PIL import Image


# Project directory
BASE_DIR = Path(__file__).resolve().parent

# IAM sample directory
SAMPLE_DIR = (
    BASE_DIR
    / "datasets"
    / "handwriting_reference"
    / "IAM"
    / "sample_lines"
)

# Input CSV
INPUT_CSV = SAMPLE_DIR / "iam_100_transcriptions.csv"

# Output CSV
OUTPUT_CSV = (
    BASE_DIR
    / "datasets"
    / "prepared"
    / "experiments"
    / "iam_ocr_predictions.csv"
)

# Tesseract location
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def main():

    print("\n========== IAM OCR EXPERIMENT ==========\n")

    # Load matched images and transcriptions
    df = pd.read_csv(INPUT_CSV)

    print("Total images:", len(df))

    ocr_results = []

    for index, row in df.iterrows():

        image_path = BASE_DIR / row["Image_Path"]

        try:

            with Image.open(image_path) as image:

                # Convert image to grayscale
                image = image.convert("L")

                # Run OCR
                extracted_text = pytesseract.image_to_string(
                    image,
                    config="--psm 7"
                )

                status = "Success"

        except Exception as error:

            extracted_text = ""
            status = "Failed"

            print("Error:", row["Image_ID"], error)

        ocr_results.append({

            "Image_ID": row["Image_ID"],

            "Actual_Text": row["Transcription"],

            "OCR_Text": extracted_text.strip(),

            "Transcription_Status": row["Status"],

            "OCR_Status": status

        })

        if (index + 1) % 10 == 0:

            print(
                f"Processed {index + 1}/{len(df)} images"
            )

    # Save results
    results_df = pd.DataFrame(ocr_results)

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    # Summary
    print("\n========== OCR RESULTS ==========")

    print("Total images:", len(results_df))

    print(
        "Successful OCR:",
        (results_df["OCR_Status"] == "Success").sum()
    )

    print(
        "Failed OCR:",
        (results_df["OCR_Status"] == "Failed").sum()
    )

    print("\nSaved file:")
    print(OUTPUT_CSV)

    print("\nSample OCR predictions:")

    print(
        results_df[
            ["Image_ID", "Actual_Text", "OCR_Text"]
        ].head(5).to_string(index=False)
    )

    print("\nIAM OCR EXPERIMENT COMPLETED!")


if __name__ == "__main__":
    main()