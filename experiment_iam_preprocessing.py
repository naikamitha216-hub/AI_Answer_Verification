import pandas as pd
import pytesseract
import re

from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


# =====================================================
# PATHS AND CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

SAMPLE_DIR = (
    BASE_DIR
    / "datasets"
    / "handwriting_reference"
    / "IAM"
    / "sample_lines"
)

INPUT_FILE = (
    BASE_DIR
    / "datasets"
    / "prepared"
    / "experiments"
    / "iam_ocr_predictions.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "datasets"
    / "prepared"
    / "experiments"
)

OUTPUT_FILE = OUTPUT_DIR / "iam_preprocessing_experiment.csv"

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# =====================================================
# TEXT NORMALIZATION
# =====================================================

def normalize_text(text):

    text = str(text).lower()

    text = re.sub(r"[^a-z0-9\s]", "", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# =====================================================
# EDIT DISTANCE
# =====================================================

def edit_distance(reference, predicted):

    rows = len(reference) + 1
    cols = len(predicted) + 1

    dp = [
        [0] * cols
        for _ in range(rows)
    ]

    for i in range(rows):
        dp[i][0] = i

    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):

        for j in range(1, cols):

            cost = (
                0
                if reference[i - 1] == predicted[j - 1]
                else 1
            )

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    return dp[-1][-1]


# =====================================================
# PREPROCESSING METHODS
# =====================================================

def preprocess_original(image):

    return image.copy()


def preprocess_grayscale(image):

    return image.convert("L")


def preprocess_contrast(image):

    image = image.convert("L")

    image = ImageEnhance.Contrast(image).enhance(2.0)

    return image


def preprocess_upscale(image):

    image = image.convert("L")

    width, height = image.size

    image = image.resize(
        (width * 2, height * 2),
        Image.Resampling.LANCZOS
    )

    return image


def preprocess_sharpen(image):

    image = image.convert("L")

    image = ImageEnhance.Contrast(image).enhance(1.5)

    image = image.filter(ImageFilter.SHARPEN)

    return image


def preprocess_threshold(image):

    image = image.convert("L")

    image = ImageOps.autocontrast(image)

    image = image.point(
        lambda pixel: 255 if pixel > 150 else 0
    )

    return image


# =====================================================
# PREPROCESSING METHODS LIST
# =====================================================

PREPROCESSING_METHODS = {

    "Original": preprocess_original,

    "Grayscale": preprocess_grayscale,

    "Contrast": preprocess_contrast,

    "Upscaling": preprocess_upscale,

    "Sharpening": preprocess_sharpen,

    "Thresholding": preprocess_threshold

}


# =====================================================
# IMAGE PATH RECONSTRUCTION
# =====================================================

def get_image_path(image_id):

    image_id = str(image_id)

    image_path = (
        SAMPLE_DIR
        / image_id[:3]
        / image_id[:7]
        / f"{image_id}.png"
    )

    return image_path


# =====================================================
# OCR
# =====================================================

def run_ocr(image):

    return pytesseract.image_to_string(
        image,
        config="--psm 7"
    ).strip()


# =====================================================
# EVALUATION
# =====================================================

def evaluate_predictions(reference, predicted):

    reference = normalize_text(reference)

    predicted = normalize_text(predicted)

    char_distance = edit_distance(
        reference,
        predicted
    )

    reference_chars = len(reference)

    cer = (
        char_distance / reference_chars
        if reference_chars > 0
        else 0
    )

    reference_words = reference.split()

    predicted_words = predicted.split()

    word_distance = edit_distance(
        reference_words,
        predicted_words
    )

    word_count = len(reference_words)

    wer = (
        word_distance / word_count
        if word_count > 0
        else 0
    )

    return cer, wer, char_distance, word_distance


# =====================================================
# MAIN EXPERIMENT
# =====================================================

def main():

    print("\n========== IAM PREPROCESSING EXPERIMENT ==========\n")

    df = pd.read_csv(INPUT_FILE)

    # Use only reliable reference transcriptions
    df = df[
        (df["Transcription_Status"] == "ok")
        & (df["OCR_Status"] == "Success")
    ].copy()

    print("Reliable images:", len(df))

    all_results = []

    # Test each preprocessing method
    for method_name, preprocess_function in PREPROCESSING_METHODS.items():

        print(f"\nTesting: {method_name}")

        total_char_errors = 0
        total_characters = 0

        total_word_errors = 0
        total_words = 0

        processed_count = 0

        for _, row in df.iterrows():

            image_path = get_image_path(
                row["Image_ID"]
            )

            if not image_path.exists():

                print(
                    "Image not found:",
                    image_path
                )

                continue

            try:

                with Image.open(image_path) as original_image:

                    processed_image = preprocess_function(
                        original_image
                    )

                    predicted_text = run_ocr(
                        processed_image
                    )

                actual_text = row["Actual_Text"]

                cer, wer, char_errors, word_errors = (
                    evaluate_predictions(
                        actual_text,
                        predicted_text
                    )
                )

                normalized_actual = normalize_text(
                    actual_text
                )

                total_char_errors += char_errors

                total_characters += len(
                    normalized_actual
                )

                total_word_errors += word_errors

                total_words += len(
                    normalized_actual.split()
                )

                processed_count += 1

            except Exception as error:

                print(
                    "Error:",
                    row["Image_ID"],
                    error
                )

        overall_cer = (
            total_char_errors / total_characters
            if total_characters > 0
            else 0
        )

        overall_wer = (
            total_word_errors / total_words
            if total_words > 0
            else 0
        )

        all_results.append({

            "Preprocessing": method_name,

            "Images_Processed": processed_count,

            "CER": overall_cer,

            "CER_Percentage": overall_cer * 100,

            "WER": overall_wer,

            "WER_Percentage": overall_wer * 100

        })

        print("Images processed:", processed_count)

        print("CER:", round(overall_cer, 4))

        print(
            "CER percentage:",
            round(overall_cer * 100, 2),
            "%"
        )

        print("WER:", round(overall_wer, 4))

        print(
            "WER percentage:",
            round(overall_wer * 100, 2),
            "%"
        )

    # =================================================
    # SAVE RESULTS
    # =================================================

    results_df = pd.DataFrame(all_results)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # =================================================
    # DISPLAY COMPARISON
    # =================================================

    print("\n========== PREPROCESSING COMPARISON ==========\n")

    print(
        results_df[
            [
                "Preprocessing",
                "Images_Processed",
                "CER_Percentage",
                "WER_Percentage"
            ]
        ].round(2).to_string(index=False)
    )

    # =================================================
    # BEST CONFIGURATIONS
    # =================================================

    if not results_df.empty and results_df["Images_Processed"].max() > 0:

        valid_results = results_df[
            results_df["Images_Processed"] > 0
        ]

        best_cer = valid_results.loc[
            valid_results["CER"].idxmin()
        ]

        best_wer = valid_results.loc[
            valid_results["WER"].idxmin()
        ]

        print("\n========== BEST RESULTS ==========")

        print(
            "Best CER:",
            best_cer["Preprocessing"],
            "-",
            round(best_cer["CER_Percentage"], 2),
            "%"
        )

        print(
            "Best WER:",
            best_wer["Preprocessing"],
            "-",
            round(best_wer["WER_Percentage"], 2),
            "%"
        )

    else:

        print("\nNo images were successfully processed.")

    print("\nSaved file:")

    print(OUTPUT_FILE)

    print("\nPREPROCESSING EXPERIMENT COMPLETED!")


# =====================================================
# RUN
# =====================================================

if __name__ == "__main__":

    main()