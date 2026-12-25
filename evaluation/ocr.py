import os

import pytesseract
from PIL import Image
from pdf2image import convert_from_path


def read_file_with_ocr(
    file_path,
    poppler_path=None,
    tesseract_path=None
):
    """
    Extract text from PDF documents and image files using Tesseract OCR.
    """

    # Step 1: Configure the Tesseract executable path
    if tesseract_path and os.path.exists(tesseract_path):
        pytesseract.pytesseract.tesseract_cmd = tesseract_path

    # Step 2: Get the file extension
    ext = os.path.splitext(file_path)[1].lower()

    # Step 3: Create a list to store extracted text
    chunks = []

    # Step 4: Process PDF files
    if ext == ".pdf":

        options = {"dpi": 300}

        # Configure Poppler if its path is provided
        if poppler_path and os.path.isdir(poppler_path):
            options["poppler_path"] = poppler_path

        # Convert PDF pages into images and extract text
        pages = convert_from_path(file_path, **options)

        for page in pages:
            chunks.append(
                pytesseract.image_to_string(page)
            )

    # Step 5: Process image files
    elif ext in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:

        with Image.open(file_path) as image:
            chunks.append(
                pytesseract.image_to_string(image)
            )

    # Step 6: Reject unsupported file types
    else:
        raise ValueError(
            "Unsupported file type. Use a PDF or image."
        )

    # Step 7: Combine text extracted from all pages
    return "\n".join(chunks)