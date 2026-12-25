from evaluation.semantic_similarity import calculate_semantic_similarity
from evaluation.predict_marks import predict_all
from dotenv import load_dotenv

from slack_notifications import (
    send_revaluation_alert,
    send_evaluation_summary
)
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
from evaluation.preprocessing import extract_teacher_marks
from evaluation.rag_evaluation import evaluate_with_rag
from evaluation.word_dictionary import WORD_DICTIONARY, SINGLE_WORDS
from flask import (
    Flask,
    request,
    render_template,
    render_template_string,
    redirect,
    url_for,
    flash,
    session
)
import inspect
from flask import session
from werkzeug.security import generate_password_hash, check_password_hash
import os
import re
import sqlite3
def get_connection():
    connection = sqlite3.connect("database/answer_verification.db")
    connection.row_factory = sqlite3.Row
    return connection
def initialize_users_table():
    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        connection.commit()

    finally:
        connection.close()

from difflib import SequenceMatcher

import pytesseract
from PIL import Image
from pdf2image import convert_from_path

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from database.database import initialize_database, get_connection

# ============================================================
# CONFIGURATION
# ============================================================

app2 = Flask(__name__)
app2.secret_key = os.environ.get(
    "FLASK_SECRET_KEY",
    "development-only-change-this-secret"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Load environment variables from project folder
load_dotenv(os.path.join(BASE_DIR, ".env"))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
ANSWER_KEY_FOLDER = os.path.join(UPLOAD_FOLDER, "answer_keys")
STUDENT_SHEET_FOLDER = os.path.join(UPLOAD_FOLDER, "student_sheets")

os.makedirs(ANSWER_KEY_FOLDER, exist_ok=True)
os.makedirs(STUDENT_SHEET_FOLDER, exist_ok=True)

# Update these paths if Poppler or Tesseract is installed elsewhere.
POPPLER_PATH = (
    r"C:\Users\Amitha\OneDrive\Documents\Poppler"
    r"\poppler-26.09.0\Library\bin"
)
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

initialize_database()


# ============================================================
# UPLOAD PAGE
# ============================================================

HTML = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>AI Answer Verification</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 40px;
            background: #f5f5f5;
        }
        .container {
            max-width: 800px;
            margin: auto;
            background: white;
            padding: 30px;
            border-radius: 10px;
        }
        h1 { text-align: center; }
        input { margin: 10px 0; }
        button {
            padding: 12px 20px;
            background: black;
            color: white;
            border: none;
            cursor: pointer;
        }
        .note { color: #555; }
    </style>
</head>
<body>
<div class="container">
    <h1>AI-Assisted Answer Verification System</h1>
    <p>Upload the answer key and student answer sheet.</p>
    <form method="POST" enctype="multipart/form-data">
        <label><b>Answer Key (PDF or image):</b></label><br>
        <input type="file" name="answer_key"
               accept=".pdf,.png,.jpg,.jpeg" required><br><br>

        <label><b>Student Answer Sheet (PDF or image):</b></label><br>
        <input type="file" name="student_sheet"
               accept=".pdf,.png,.jpg,.jpeg" required><br><br>

        <button type="submit">START EVALUATION</button>
    </form>
    <p class="note">
        Note: The system provides a preliminary word-matching score and
        revaluation recommendation. A teacher should make the final decision.
    </p>
</div>
</body>
</html>
"""


# ============================================================
# TEXT CLEANING AND QUESTION EXTRACTION
# ============================================================

def clean_text(text):
    """Normalize text for a basic word-sequence comparison."""

    text = text.lower()

    # Remove teacher marks information.
    text = re.sub(
        r"teacher\s*marks\s*:\s*\d+\s*/\s*\d+",
        " ",
        text,
        flags=re.IGNORECASE
    )

    # Dynamically remove all question headings (Q1 to Qn).
    text = re.sub(
        r"\bq\s*\d+\s*[.:)]",
        " ",
        text,
        flags=re.IGNORECASE
    )

    # Remove special characters.
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Normalize spaces.
    text = re.sub(r"\s+", " ", text)

    return text.strip()



def extract_questions(text):
    """
    Extract questions from different answer-sheet formats.
    Supports Q1, Q 2, Question 3, Que 4, Q.5, 6., and 7).
    """

    questions = {}

    heading = (
        r"^\s*[|¦]?\s*"
        r"(?:Q(?:UESTION|UE)?\s*\.?\s*)?"
        r"(\d+)\s*[.:)]?\s+"
    )

    pattern = (
        r"(?im)" + heading +
        r"(.*?)"
        r"(?=" + heading + r"|\Z)"
    )

    matches = re.finditer(pattern, text or "", re.DOTALL)

    for match in matches:
        question_number = "Q" + match.group(1)
        question_answer = match.group(2).strip()

        if question_answer and question_number not in questions:
            questions[question_number] = question_answer

    return questions






def extract_teacher_marks(student_answer_text):
    """
    Extract teacher marks despite common OCR spelling errors.
    Supports different question-heading formats.
    """

    teacher_marks = {}

    heading = (
        r"^\s*[|¦]*\s*"
        r"(?:Q(?:UESTION|UE)?\s*\.?\s*)?"
        r"(\d+)\s*[.:)]?\s+"
    )

    matches = list(
        re.finditer(
            heading,
            student_answer_text or "",
            re.IGNORECASE | re.MULTILINE
        )
    )

    marks_pattern = re.compile(
        r"T\w{2,10}\s+M\w{2,10}\s*[:;]?\s*"
        r"(\d+(?:\.\d+)?)\s*/\s*"
        r"(\d+(?:\.\d+)?)",
        re.IGNORECASE
    )

    for i, match in enumerate(matches):

        question = "Q" + match.group(1)

        start = match.end()

        end = (
            matches[i + 1].start()
            if i + 1 < len(matches)
            else len(student_answer_text)
        )

        question_text = student_answer_text[start:end]

        mark_match = marks_pattern.search(question_text)

        if mark_match and question not in teacher_marks:

            awarded = float(mark_match.group(1))
            maximum = float(mark_match.group(2))

    # Validate extracted marks
            if maximum > 0 and 0 <= awarded <= maximum:

                teacher_marks[question] = {
                    "awarded": awarded,
                    "maximum": maximum
           }

            else:
                print(
                    f"Invalid OCR marks ignored for {question}: "
                    f"{awarded}/{maximum}"
              )

    return teacher_marks


# ============================================================
# OCR HELPERS
# ============================================================

def preprocess_ocr_image(image):
    """
    Improve handwritten OCR using grayscale,
    resizing, denoising and adaptive thresholding.
    """

    # Convert to grayscale
    image = image.convert("L")

    # Improve contrast
    image = ImageOps.autocontrast(image)

    # Enlarge image
    if image.width < 1800:
        scale = 3
        image = image.resize(
            (image.width * scale, image.height * scale),
            Image.Resampling.LANCZOS
        )

    # Remove small image noise
    image = image.filter(ImageFilter.MedianFilter(size=3))

    # Improve sharpness
    image = image.filter(ImageFilter.SHARPEN)

    # Improve contrast
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(1.8)

    # Return processed image
    return image

def read_file_with_ocr(file_path):
    """
    OCR a PDF or supported image file.
    Compare PSM 4, 6 and 11.
    """

    extension = os.path.splitext(file_path)[1].lower()
    extracted_text = []

    if extension == ".pdf":

        if os.path.isdir(POPPLER_PATH):
            pages = convert_from_path(
                file_path,
                dpi=300,
                poppler_path=POPPLER_PATH
            )
        else:
            pages = convert_from_path(file_path, dpi=300)

    elif extension in (".png", ".jpg", ".jpeg"):

        image = Image.open(file_path)
        pages = [image]

    else:
        raise ValueError(
            "Unsupported file type. Upload a PDF or image."
        )

    for page in pages:

        processed_image = preprocess_ocr_image(page)

        ocr_results = {}

        for psm in [4, 6, 11]:

            text = pytesseract.image_to_string(
                processed_image,
                config=f"--oem 1 --psm {psm}"
            )

            ocr_results[psm] = text

            print(f"\n========== OCR OUTPUT: PSM {psm} ==========")
            print(text)
            print("==========================================")

        # Use PSM 6 temporarily for evaluation.
        extracted_text.append(ocr_results[4])

        if extension in (".png", ".jpg", ".jpeg"):
            image.close()

    full_text = "\n".join(extracted_text)
    print("\n========== FINAL STUDENT OCR ==========")
    print(full_text)
    print("=======================================")
    # Remove unwanted OCR separators at the beginning of lines.
    full_text = re.sub(
        r"(?m)^\s*[|¦]+\s*",
        "",
        full_text
    )

    # Correct common OCR mistakes in the Q1 heading.
    full_text = re.sub(
        r"(?im)^(\s*)Q[tIl]\s*[.:)]",
        r"\1Q1.",
        full_text
    )

    print("\n========== RAW OCR TEXT ==========")
    print(full_text)
    print("==================================")

    return full_text



# ============================================================
# WORD-MATCHING SCORE AND RULE-BASED MARK SUGGESTION
# ============================================================

def calculate_accuracy(key_text, student_text):
    key_words = clean_text(key_text).split()
    student_words = clean_text(student_text).split()

    if not key_words:
        return 0.0

    matcher = SequenceMatcher(None, key_words, student_words)
    matching_words = sum(
        i2 - i1
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
        if tag == "equal"
    )

    return round((matching_words / len(key_words)) * 100, 2)


def suggest_marks(accuracy, max_marks):
    """
    Simple rule-based estimate for prototype use.
    This is not a trained AI model and is not a validated grading method.
    """
    if accuracy >= 90:
        return max_marks
    elif accuracy >= 80:
        return round(max_marks * 0.9)
    elif accuracy >= 70:
        return round(max_marks * 0.8)
    elif accuracy >= 60:
        return round(max_marks * 0.7)
    elif accuracy >= 50:
        return round(max_marks * 0.6)
    return round(max_marks * 0.5)


# ============================================================
# FLASK ROUTE
# ============================================================
@app2.route("/")
def main_page():
    return render_template("index.html")
@app2.route("/upload", methods=["GET", "POST"])
def home2():
    if request.method == "GET":
        return render_template("upload.html")

    answer_key = request.files.get("answer_key")
    student_sheet = request.files.get("student_sheet")

    if (
        answer_key is None or student_sheet is None
        or not answer_key.filename or not student_sheet.filename
    ):
        return "Please upload both files.", 400

    allowed_extensions = {".pdf", ".png", ".jpg", ".jpeg"}
    key_extension = os.path.splitext(answer_key.filename)[1].lower()
    student_extension = os.path.splitext(student_sheet.filename)[1].lower()

    if key_extension not in allowed_extensions:
        return "The answer key must be a PDF or image file.", 400
    if student_extension not in allowed_extensions:
        return "The student answer sheet must be a PDF or image file.", 400

    # Use a simple filename to avoid saving user-supplied directory paths.
    key_filename = os.path.basename(answer_key.filename)
    student_filename = os.path.basename(student_sheet.filename)

    answer_key_path = os.path.join(ANSWER_KEY_FOLDER, key_filename)
    student_sheet_path = os.path.join(STUDENT_SHEET_FOLDER, student_filename)

    answer_key.save(answer_key_path)
    student_sheet.save(student_sheet_path)

    try:
        answer_key_text = read_file_with_ocr(answer_key_path)
        student_answer_text = read_file_with_ocr(student_sheet_path)
    except Exception as error:
        return (
            "Could not read the uploaded files. Check that Tesseract and "
            f"Poppler are installed correctly. Details: {error}",
            500,
        )

    answer_key_questions = extract_questions(answer_key_text)
    student_questions = extract_questions(student_answer_text)
    teacher_marks_data = extract_teacher_marks(student_answer_text)
    print("\nDEBUG TEACHER MARKS:")
    print(teacher_marks_data)

    print("\nFUNCTION SOURCE FILE:")
    print(inspect.getsourcefile(extract_teacher_marks))

    print("\nACTUAL FUNCTION CODE:")
    print(inspect.getsource(extract_teacher_marks))
    
    MAX_MARKS = 5
    REVALUATION_THRESHOLD = 1

    results = []

    print("\n========== QUESTION DEBUG ==========")
    print("ANSWER KEY KEYS:", list(answer_key_questions.keys()))
    print("STUDENT ANSWER KEYS:", list(student_questions.keys()))
    print("TEACHER MARKS KEYS:", list(teacher_marks_data.keys()))
    print("ANSWER KEY COUNT:", len(answer_key_questions))
    print("STUDENT ANSWER COUNT:", len(student_questions))
    print("====================================\n")


# PROCESS ALL QUESTIONS DYNAMICALLY
    for q in answer_key_questions:

        print("\nLOOP ENTERED:", repr(q))

        # Check whether student answer exists
        if q not in student_questions:
            print("SKIPPED QUESTION:", q)
            continue

        print("PROCESSING QUESTION:", q)

        # STEP 1: Get teacher marks and maximum marks
        teacher_data = teacher_marks_data.get(q)

        if isinstance(teacher_data, dict):
            teacher_marks = teacher_data.get("awarded")
            question_max_marks = teacher_data.get("maximum")
        else:
            teacher_marks = teacher_data
            question_max_marks = None

        if question_max_marks is None or question_max_marks <= 0:
            question_max_marks = MAX_MARKS

        # STEP 2: Word matching
        accuracy = calculate_accuracy(
            answer_key_questions[q],
            student_questions[q]
        )

        # STEP 3: MiniLM semantic similarity
        semantic_similarity = calculate_semantic_similarity(
            answer_key_questions[q],
            student_questions[q]
        )

        # STEP 4: MLP AND LIGHTGBM PREDICTIONS
        mlp_marks = None
        lightgbm_marks = None
        selected_model = None
        ml_suggested_marks = None
        model_prediction = None
        ml_raw_marks = None
        ml_error = None

        try:
            ml_result = predict_all(
                answer_key=answer_key_questions[q],
                student_answer=student_questions[q],
                max_marks=question_max_marks
            )

            mlp_marks = ml_result["mlp"]["suggested_marks"]
            lightgbm_marks = ml_result["lightgbm"]["suggested_marks"]

            selected_model = ml_result["model_selection"]
            ml_suggested_marks = ml_result["suggested_marks"]
            model_prediction = ml_result["selected_prediction"]["normalized_score"]

            ml_raw_marks = ml_result["selected_prediction"]["raw_marks"]
            print("MLP PREDICTION:", mlp_marks)
            print("LIGHTGBM PREDICTION:", lightgbm_marks)
            print("SELECTED MODEL:", selected_model)
            print("SELECTED ML MARKS:", ml_suggested_marks)

        except Exception as e:
            ml_error = str(e)
            print("ML MODEL PREDICTION FAILED:", ml_error)

        # STEP 5: RAG + LLM evaluation
        llm_suggested_marks = None
        rag_feedback = ""
        rag_similarity = 0.0
        retrieved_context = ""

        try:
            rag_result = evaluate_with_rag(
                answer_key=answer_key_questions[q],
                student_answer=student_questions[q],
                max_marks=question_max_marks,
                question_text=q
            )

            if "error" in rag_result:
                rag_feedback = rag_result["error"]

            else:
                rag_feedback = rag_result["llm_feedback"]
                rag_similarity = rag_result["semantic_similarity"]
                retrieved_context = rag_result["retrieved_context"]

                llm_suggested_marks = rag_result.get("suggested_marks")

        except Exception as e:
            rag_feedback = f"RAG evaluation failed: {str(e)}"

        # STEP 6: Word-match status
        if accuracy >= 90:
            accuracy_status = "90% or higher word match"
        else:
            accuracy_status = "Below 90% word match"

        # STEP 7: Determine final AI marks
        if llm_suggested_marks is not None:

            ai_marks = max(
                0,
                min(question_max_marks, float(llm_suggested_marks))
            )

            marks_source = "RAG + LLM"

        elif ml_suggested_marks is not None:

            ai_marks = max(
                0,
                min(question_max_marks, float(ml_suggested_marks))
            )

            marks_source = f"Selected ML Model ({selected_model})"

        else:

            ai_marks = suggest_marks(
                accuracy,
                question_max_marks
            )

            marks_source = "Word-match fallback"

        # STEP 8: Revaluation decision
        if teacher_marks is None:

            difference = None
            decision = "TEACHER MARKS NOT FOUND"

        else:

            difference = round(
                abs(float(teacher_marks) - ai_marks),
                2
            )

            if difference >= REVALUATION_THRESHOLD:
                decision = "REVALUATION RECOMMENDED"
            else:
                decision = "NO REVALUATION"

        # STEP 9: Store evaluation results
        results.append({

            "question": q,

            "accuracy": accuracy,
            "accuracy_status": accuracy_status,

            "semantic_similarity": semantic_similarity,

            "rag_similarity": rag_similarity,
            "retrieved_context": retrieved_context,
            "rag_feedback": rag_feedback,

            "mlp_marks": mlp_marks,
            "lightgbm_marks": lightgbm_marks,
            "rag_marks": llm_suggested_marks,
            "selected_model": selected_model,
            "ml_suggested_marks": ml_suggested_marks,
            "model_prediction": model_prediction,
            "ml_raw_marks": ml_raw_marks,
            "ml_error": ml_error,

            "teacher_marks": teacher_marks,
            "ai_marks": ai_marks,
            "marks_source": marks_source,

            "difference": difference,
            "decision": decision,

            "max_marks": question_max_marks

        })

        print("DEBUG - Current question:", q)
        print("DEBUG - Total results:", len(results))

    print("\n========== FINAL EVALUATION ==========")
    print("TOTAL QUESTIONS EVALUATED:", len(results))

    for result in results:
        print(
            result["question"],
            "| Teacher:", result["teacher_marks"],
            "| AI:", result["ai_marks"],
            "| Difference:", result["difference"],
            "| Decision:", result["decision"]
      )

    print("======================================\n")

    
    # ========================================================
    # SAVE EVALUATION AND QUESTION RESULTS TO SQLITE
    # ========================================================
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            INSERT INTO evaluations (
                student_name,
                subject,
                answer_key_filename,
                student_sheet_filename
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                "Student",
                "Software Engineering",
                key_filename,
                student_filename,
            ),
        )
        evaluation_id = cursor.lastrowid
        for result in results:
            cursor.execute(
                """
                INSERT INTO evaluation_results (
                    evaluation_id,
                    question_number,
                    accuracy,
                    semantic_similarity,
                    teacher_marks,
                    max_marks,
                    ai_suggested_marks,
                    marks_difference,
                    decision,
                    rag_similarity,
                    retrieved_context,
                    rag_feedback,
                    mlp_marks,
                    lightgbm_marks,
                    rag_marks,
                    selected_model,
                    ml_suggested_marks,
                    model_prediction,
                    ml_raw_marks,
                    ml_error,
                    marks_source
                )
                VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    evaluation_id,
                    result["question"],
                    result["accuracy"],
                    result["semantic_similarity"],
                    result["teacher_marks"],
                    result["max_marks"],
                    result["ai_marks"],
                    result["difference"],
                    result["decision"],
                    result.get("rag_similarity"),
                    result.get("retrieved_context"),
                    result.get("rag_feedback"),
                    result.get("mlp_marks"),
                    result.get("lightgbm_marks"),
                    result.get("rag_marks"),
                    result.get("selected_model"),
                    result.get("ml_suggested_marks"),
                    result.get("model_prediction"),
                    result.get("ml_raw_marks"),
                    result.get("ml_error"),
                    result.get("marks_source")
                )
            )    

        connection.commit()
        print(f"Evaluation {evaluation_id} saved successfully!")
    except Exception as error:
        connection.rollback()
        print(f"Database error: {error}")
        raise
    finally:
        connection.close()

    # ========================================================
    # SLACK NOTIFICATIONS - SEPM CCA INTEGRATION
    # ========================================================

    print("\n========== SLACK NOTIFICATION PROCESS ==========")

    # STEP 1: Find questions recommended for revaluation
    recommended_results = [
        result for result in results
        if result["decision"] == "REVALUATION RECOMMENDED"
        and result["teacher_marks"] is not None
    ]

    # STEP 2: Send individual revaluation alerts
    for result in recommended_results:

        send_revaluation_alert(
            evaluation_id=evaluation_id,
            question=result["question"],
            max_marks=result["max_marks"],
            teacher_marks=float(result["teacher_marks"]),
            ai_marks=float(result["ai_marks"])
        )

    # STEP 3: Calculate evaluation summary
    total_questions = len(results)

    revaluation_count = sum(
        1 for result in results
        if result["decision"] == "REVALUATION RECOMMENDED"
    )

    no_revaluation_count = sum(
        1 for result in results
        if result["decision"] == "NO REVALUATION"
    )

    marks_not_found_count = sum(
        1 for result in results
        if result["decision"] == "TEACHER MARKS NOT FOUND"
    )

    # STEP 4: Send evaluation summary to Slack
    send_evaluation_summary(
        evaluation_id=evaluation_id,
        total_questions=total_questions,
        revaluation_count=revaluation_count
    )

    print("Slack notification process completed.")

    print("===============================================\n")

    # ========================================================
    # BUILD RESULT TABLE
    # ========================================================

    table_rows = ""

    for result in results:

        if result["decision"] == "REVALUATION RECOMMENDED":
            row_style = 'style="background:#ffdddd;font-weight:bold;"'
        elif result["decision"] == "NO REVALUATION":
            row_style = 'style="background:#ddffdd;"'
        else:
            row_style = 'style="background:#fff2cc;"'

        teacher_display = (
            f'{result["teacher_marks"]}/{result["max_marks"]}'
            if result["teacher_marks"] is not None
            else "Not detected"
        )

        difference_display = (
            str(result["difference"])
            if result["difference"] is not None
            else "N/A"
        )

        semantic_display = f'{result["semantic_similarity"]:.4f}'

        average_score = (
            result["accuracy"] +
            (result["semantic_similarity"] * 100)
        ) / 2

        average_display = f"{average_score:.2f}%"

        mlp_display = (
            f'{result["mlp_marks"]}/{result["max_marks"]}'
            if result["mlp_marks"] is not None
            else "Not available"
        )

        lightgbm_display = (
            f'{result["lightgbm_marks"]}/{result["max_marks"]}'
            if result["lightgbm_marks"] is not None
            else "Not available"
        )

        rag_display = (
            f'{result["rag_marks"]}/{result["max_marks"]}'
            if result["rag_marks"] is not None
            else "Not available"
        )

        table_rows += f"""
        <tr {row_style}>
            <td>{result["question"]}</td>
            <td>{result["accuracy"]:.2f}%</td>
            <td>{semantic_display}</td>
            <td>{average_display}</td>
            <td>{result["accuracy_status"]}</td>
            <td>{mlp_display}</td>
            <td>{lightgbm_display}</td>
            <td>{rag_display}</td>
            <td>{teacher_display}</td>
            <td>{result["ai_marks"]}/{result["max_marks"]}</td>
            <td>{result["marks_source"]}</td>
            <td>{difference_display}</td>
            <td>{result["decision"]}</td>
        </tr>
        """


    # ========================================================
    # RESULT PAGE
    # ========================================================

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>Evaluation Result</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 30px;
                background: #f5f5f5;
            }}
            .container {{
                max-width: 1200px;
                margin: auto;
                background: white;
                padding: 30px;
                border-radius: 10px;
            }}
            table {{
                width: 100%;
                border-collapse: collapse;
                margin-top: 20px;
            }}
            th, td {{
                border: 1px solid #ccc;
                padding: 12px;
                text-align: center;
            }}
            th {{ background: #222; color: white; }}
            pre {{
                white-space: pre-wrap;
                overflow-wrap: anywhere;
                background: #f0f0f0;
                padding: 15px;
            }}
            .notice {{
                background: #fff2cc;
                padding: 12px;
                border-radius: 5px;
            }}
        </style>
    </head>
    <body>
    <div class="container">
        <h1>AI-Assisted Answer Verification Result</h1>
        <p><b>Evaluation ID:</b> {evaluation_id}</p>

        <h2>Questions Extracted</h2>
        <p><b>Answer Key:</b> {list(answer_key_questions.keys())}</p>
        <p><b>Student Answer Sheet:</b> {list(student_questions.keys())}</p>

        <h2>Evaluation Results</h2>
        <table>
            <tr>
                <th>Question</th>
                <th>Word Match</th>
                <th>Semantic Similarity</th>
                <th>Average Score</th>
                <th>90% Check</th>
                <th>MLP Prediction</th>
                <th>LightGBM Prediction</th>
                <th>RAG + LLM Prediction</th>
                <th>Teacher Marks</th>
                <th>Final Suggested Marks</th>
                <th>Marks Source</th>
                <th>Difference</th>
                <th>Decision</th>
            </tr>
            {table_rows}
        </table>

        <p><b>Revaluation threshold:</b> {REVALUATION_THRESHOLD} mark</p>

        <p class="notice">
            This is a preliminary word-sequence matching prototype.
            It does not establish semantic correctness or guarantee 90%
            grading accuracy. A teacher must review any recommendation.
        </p>

        <hr>
        <h2>Answer Key OCR Text</h2>
        <pre>{answer_key_text}</pre>

        <hr>
        <h2>Student Answer OCR Text</h2>
        <pre>{student_answer_text}</pre>

        <br>
        <a href="/">&#8592; Upload Again</a>
    </div>
    </body>
    </html>
   """
# ============================================================
# EVALUATION HISTORY
# ============================================================

@app2.route("/history")
def history():
    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                id,
                student_name,
                subject,
                answer_key_filename,
                student_sheet_filename,
                evaluation_date
            FROM evaluations
            ORDER BY id DESC
        """)

        evaluations = cursor.fetchall()

        return render_template(
            "history.html",
            evaluations=evaluations
        )

    finally:
        connection.close()

@app2.route("/evaluation/<int:evaluation_id>")
def view_evaluation(evaluation_id):

    connection = get_connection()

    try:
        cursor = connection.cursor()

        # Fetch evaluation information
        cursor.execute(
            "SELECT * FROM evaluations WHERE id = ?",
            (evaluation_id,)
        )

        evaluation = cursor.fetchone()

        if evaluation is None:
            return "Evaluation not found", 404

        # Fetch all evaluation results, including model predictions
        cursor.execute("""
            SELECT
                question_number,
                accuracy,
                semantic_similarity,
                teacher_marks,
                max_marks,
                ai_suggested_marks,
                marks_difference,
                decision,
                rag_similarity,
                retrieved_context,
                rag_feedback,
                mlp_marks,
                lightgbm_marks,
                rag_marks,
                selected_model,
                ml_suggested_marks,
                model_prediction,
                ml_raw_marks,
                ml_error,
                marks_source
            FROM evaluation_results
            WHERE evaluation_id = ?
            ORDER BY id
        """, (evaluation_id,))

        results = cursor.fetchall()

        return render_template(
            "result.html",
            evaluation_id=evaluation_id,
            evaluation=evaluation,
            results=results
        )

    finally:
        connection.close()

@app2.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template("register.html", error=None)

    full_name = request.form.get("full_name", "").strip()
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    confirm_password = request.form.get("confirm_password", "")

    if not full_name or not username or not password:
        return render_template(
            "register.html",
            error="Please fill in all fields."
        )

    if len(username) < 3:
        return render_template(
            "register.html",
            error="Username must contain at least 3 characters."
        )

    if len(password) < 8:
        return render_template(
            "register.html",
            error="Password must contain at least 8 characters."
        )

    if password != confirm_password:
        return render_template(
            "register.html",
            error="Passwords do not match."
        )

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO users (full_name, username, password_hash)
            VALUES (?, ?, ?)
        """, (
            full_name,
            username,
            generate_password_hash(password)
        ))

        connection.commit()

    except sqlite3.IntegrityError:
        return render_template(
            "register.html",
            error="This username already exists. Please choose another."
        )

    finally:
        connection.close()

    flash("Account created successfully! Please log in.", "success")
    return redirect(url_for("login"))

@app2.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "GET":
        return render_template("login.html", error=None)

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT id, full_name, username, password_hash
            FROM users
            WHERE username = ? COLLATE NOCASE
            """,
            (username,)
        )

        user = cursor.fetchone()

        if user and check_password_hash(
            user["password_hash"], password
        ):
            session["user_id"] = user["id"]
            session["full_name"] = user["full_name"]

            return redirect(url_for("dashboard"))

        return render_template(
            "login.html",
            error="Invalid username or password. Please try again."
        )

    finally:
        connection.close()
@app2.route("/dashboard")
def dashboard():
    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT id, student_name, subject,
                   answer_key_filename, student_sheet_filename,
                   evaluation_date
            FROM evaluations
            ORDER BY id DESC
        """)

        evaluations = cursor.fetchall()

        return render_template(
            "dashboard.html",
            evaluations=evaluations
        )

    finally:
        connection.close()
@app2.route("/delete-evaluation/<int:evaluation_id>", methods=["POST"])
def delete_evaluation(evaluation_id):
    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute(
            "DELETE FROM evaluation_results WHERE evaluation_id = ?",
            (evaluation_id,)
        )

        cursor.execute(
            "DELETE FROM evaluations WHERE id = ?",
            (evaluation_id,)
        )

        connection.commit()

    finally:
        connection.close()

    return redirect(url_for("history"))
@app2.route("/logout", methods=["POST"])
def logout():
    session.clear()
    flash("You have been logged out successfully.", "success")
    return redirect(url_for("home2"))
@app2.route("/ai-results")
def ai_results():
    connection = get_connection()
    evaluations = connection.execute(
        "SELECT * FROM evaluations ORDER BY id DESC"
    ).fetchall()
    connection.close()

    return render_template(
        "ai_results.html",
        evaluations=evaluations
    )
# ============================================================
# START APP
# ============================================================
if __name__ == "__main__":
    initialize_database()
    initialize_users_table()
    print("AI Answer Verification System starting...")
    print("Open http://127.0.0.1:5000 in your browser.")
    app2.run(debug=True)
