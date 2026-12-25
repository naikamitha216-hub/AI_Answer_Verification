"""
config.py - central settings for AI_Answer_Verification.

Usage in any file:
    from config import Config
    Config.init_folders()
    print(Config.DB_PATH)

Secrets (SECRET_KEY, API keys) are read from environment variables or a .env file,
so they never need to be hard-coded or committed to Git.
"""

import os
import logging
from pathlib import Path

# Optional: load a .env file if python-dotenv is installed (pip install python-dotenv)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class Config:
    # ------------------------------------------------------------------
    # Base paths
    # ------------------------------------------------------------------
    BASE_DIR = Path(__file__).resolve().parent

    # ------------------------------------------------------------------
    # Flask / security
    # ------------------------------------------------------------------
    SECRET_KEY = os.getenv("SECRET_KEY", "change-this-secret-key-in-production")
    DEBUG = os.getenv("FLASK_DEBUG", "True").lower() == "true"
    HOST = os.getenv("HOST", "127.0.0.1")
    PORT = int(os.getenv("PORT", 5000))

    # ------------------------------------------------------------------
    # Database
    # ------------------------------------------------------------------
    DATABASE_DIR = BASE_DIR / "database"
    DB_PATH = DATABASE_DIR / "answer_verification.db"
    SCHEMA_PATH = DATABASE_DIR / "schema.sql"

    # ------------------------------------------------------------------
    # Upload folders (runtime input from the web app)
    # ------------------------------------------------------------------
    UPLOAD_DIR = BASE_DIR / "uploads"
    UPLOAD_ANSWER_KEYS = UPLOAD_DIR / "answer_keys"
    UPLOAD_STUDENT_SHEETS = UPLOAD_DIR / "student_sheets"
    UPLOAD_PROCESSED = UPLOAD_DIR / "processed"

    ALLOWED_EXTENSIONS = {"pdf", "png", "jpg", "jpeg", "txt"}
    MAX_CONTENT_LENGTH = 25 * 1024 * 1024  # 25 MB per upload

    # ------------------------------------------------------------------
    # Reports and logs
    # ------------------------------------------------------------------
    REPORTS_DIR = BASE_DIR / "reports" / "generated"
    LOG_DIR = BASE_DIR / "logs"
    LOG_FILE = LOG_DIR / "application.log"
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

    # ------------------------------------------------------------------
    # Static datasets (training / evaluation reference data)
    # ------------------------------------------------------------------
    DATASETS_DIR = BASE_DIR / "datasets"
    HANDWRITTEN_DIR = DATASETS_DIR / "handwritten_answers"
    CORRECTED_DIR = DATASETS_DIR / "corrected_answers"
    DATASET_ANSWER_KEYS = DATASETS_DIR / "answer_keys"
    ANSWER_KEY_FILE = DATASET_ANSWER_KEYS / "answerkey.txt"
    QUESTION_FILE = DATASET_ANSWER_KEYS / "Question.txt"

    GRADING_DIR = DATASETS_DIR / "grading_datasets"
    MOHLER_CSV = GRADING_DIR / "Mohler" / "mohler_dataset_edited.csv"
    ASAG_DIR = GRADING_DIR / "ASAG2024"
    ASAG_TRAIN = ASAG_DIR / "train.csv"
    ASAG_VALIDATION = ASAG_DIR / "validation.csv"
    ASAG_TEST = ASAG_DIR / "test.csv"
    TEACHER_MARKS_CSV = GRADING_DIR / "teacher_marks" / "Teacher_manual_marks_Anonymized.csv"

    SEMANTIC_DIR = DATASETS_DIR / "semantic_similarity"
    CW2_TRAIN = SEMANTIC_DIR / "cw2_train.csv"
    CW2_DEV = SEMANTIC_DIR / "cw2_dev.csv"

    IAM_DIR = DATASETS_DIR / "handwriting_reference" / "IAM"

    WORD_DICTIONARY_FILE = BASE_DIR / "word_dictionary.txt"

    # ------------------------------------------------------------------
    # OCR settings
    # ------------------------------------------------------------------
    # Windows example: C:\Program Files\Tesseract-OCR\tesseract.exe
    TESSERACT_CMD = os.getenv("TESSERACT_CMD", "")
    POPPLER_PATH = os.getenv("POPPLER_PATH", "")  # needed by pdf2image on Windows
    OCR_LANGUAGE = os.getenv("OCR_LANGUAGE", "eng")
    PDF_DPI = int(os.getenv("PDF_DPI", 300))

    # ------------------------------------------------------------------
    # Evaluation settings
    # ------------------------------------------------------------------
    SEMANTIC_MODEL_NAME = os.getenv("SEMANTIC_MODEL_NAME", "all-MiniLM-L6-v2")
    DEFAULT_MAX_MARKS = float(os.getenv("DEFAULT_MAX_MARKS", 10))

    # Weights for the final score (should add up to 1.0)
    WEIGHT_SEMANTIC = float(os.getenv("WEIGHT_SEMANTIC", 0.5))
    WEIGHT_CONCEPT = float(os.getenv("WEIGHT_CONCEPT", 0.3))
    WEIGHT_RAG = float(os.getenv("WEIGHT_RAG", 0.2))

    # Revaluation triggers when AI marks and teacher marks differ by more than this
    REVALUATION_THRESHOLD = float(os.getenv("REVALUATION_THRESHOLD", 1.5))

    # ------------------------------------------------------------------
    # RAG / external API (leave empty if you run everything locally)
    # ------------------------------------------------------------------
    API_KEY = os.getenv("API_KEY", "")
    RAG_TOP_K = int(os.getenv("RAG_TOP_K", 3))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @classmethod
    def init_folders(cls):
        """Create every runtime folder that does not exist yet."""
        folders = [
            cls.DATABASE_DIR,
            cls.UPLOAD_ANSWER_KEYS,
            cls.UPLOAD_STUDENT_SHEETS,
            cls.UPLOAD_PROCESSED,
            cls.REPORTS_DIR,
            cls.LOG_DIR,
            cls.HANDWRITTEN_DIR,
            cls.CORRECTED_DIR,
            cls.DATASET_ANSWER_KEYS,
            cls.GRADING_DIR / "Mohler",
            cls.ASAG_DIR,
            cls.GRADING_DIR / "teacher_marks",
            cls.SEMANTIC_DIR,
            cls.IAM_DIR,
            cls.BASE_DIR / "static" / "images",
        ]
        for folder in folders:
            folder.mkdir(parents=True, exist_ok=True)

    @classmethod
    def allowed_file(cls, filename):
        """True if the filename has an allowed extension."""
        return "." in filename and filename.rsplit(".", 1)[1].lower() in cls.ALLOWED_EXTENSIONS

    @classmethod
    def setup_logging(cls):
        """Send logs to logs/application.log and the console."""
        cls.LOG_DIR.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=getattr(logging, cls.LOG_LEVEL.upper(), logging.INFO),
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            handlers=[
                logging.FileHandler(cls.LOG_FILE, encoding="utf-8"),
                logging.StreamHandler(),
            ],
        )

    @classmethod
    def check_dataset_files(cls):
        """Return a dict of {name: exists} for the key dataset files."""
        files = {
            "answerkey.txt": cls.ANSWER_KEY_FILE,
            "Question.txt": cls.QUESTION_FILE,
            "Mohler CSV": cls.MOHLER_CSV,
            "ASAG2024 train": cls.ASAG_TRAIN,
            "ASAG2024 validation": cls.ASAG_VALIDATION,
            "ASAG2024 test": cls.ASAG_TEST,
            "Teacher marks CSV": cls.TEACHER_MARKS_CSV,
            "cw2_train": cls.CW2_TRAIN,
            "cw2_dev": cls.CW2_DEV,
        }
        return {name: path.exists() for name, path in files.items()}


if __name__ == "__main__":
    # Run `python config.py` to create folders and see what is missing.
    Config.init_folders()
    Config.setup_logging()
    print("Folders created.\n")
    for name, ok in Config.check_dataset_files().items():
        print(f"{'OK     ' if ok else 'MISSING'}  {name}")