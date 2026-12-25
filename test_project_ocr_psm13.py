import os
import pytesseract
from PIL import Image, ImageOps, ImageFilter, ImageEnhance
from pdf2image import convert_from_path


# ============================================================
# CONFIGURATION
# ============================================================

POPPLER_PATH = (
    r"C:\Users\Amitha\OneDrive\Documents\Poppler"
    r"\poppler-26.09.0\Library\bin"
)
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
OUTPUT_DIR = "datasets/prepared/experiments"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# EXISTING PROJECT PREPROCESSING
# ============================================================

def preprocess_ocr_image(image):

    image = image.convert("L")

    image = ImageOps.autocontrast(image)

    if image.width < 1800:

        scale = 3

        image = image.resize(
            (image.width * scale, image.height * scale),
            Image.Resampling.LANCZOS
        )

    image = image.filter(ImageFilter.MedianFilter(size=3))

    image = image.filter(ImageFilter.SHARPEN)

    enhancer = ImageEnhance.Contrast(image)

    image = enhancer.enhance(1.8)

    return image


# ============================================================
# OCR USING PSM 13
# ============================================================

def test_psm13(file_path):

    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".pdf":

        if os.path.isdir(POPPLER_PATH):

            pages = convert_from_path(
                file_path,
                dpi=300,
                poppler_path=POPPLER_PATH
            )

        else:

            pages = convert_from_path(
                file_path,
                dpi=300
            )

    elif extension in (".png", ".jpg", ".jpeg"):

        image = Image.open(file_path)

        pages = [image]

    else:

        raise ValueError("Unsupported file type")

    extracted_text = []

    for page_number, page in enumerate(pages, start=1):

        processed_image = preprocess_ocr_image(page)

        text = pytesseract.image_to_string(
            processed_image,
            config="--oem 1 --psm 13"
        )

        extracted_text.append(text)

        print(f"\n========== PAGE {page_number} ==========")

        print(text)

        print("=" * 50)

        processed_image.close()

    return "\n".join(extracted_text)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("\n========== PROJECT PSM 13 OCR TEST ==========\n")

    file_path = input(
        "Enter the full path of a sample answer-sheet PDF or image: "
    ).strip().strip('"')

    if not os.path.exists(file_path):

        print("\nFile not found!")

    else:

        result = test_psm13(file_path)

        output_file = os.path.join(
            OUTPUT_DIR,
            "project_psm13_test.txt"
        )

        with open(
            output_file,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(result)

        print("\n========== TEST COMPLETED ==========")

        print("Saved OCR text to:")

        print(output_file)