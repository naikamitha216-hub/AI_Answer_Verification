from flask import Flask, request, render_template_string, render_template
import os
import re
from difflib import SequenceMatcher

import pytesseract
from PIL import Image
from pdf2image import convert_from_path

from database.database import initialize_database, get_connection


# ============================================================
# CONFIGURATION
# ============================================================

app2 = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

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
    text = re.sub(r"teacher\s*marks\s*:\s*\d+\s*/\s*\d+", " ", text,
                  flags=re.IGNORECASE)
    text = re.sub(r"\bq[1-3]\s*[\.:)]", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_questions(text):
    """
    Extract Q1, Q2 and Q3 sections when the OCR text contains headings
    such as Q1., Q2. and Q3.
    """
    questions = {}
    for q_num in ("1", "2", "3"):
        pattern = rf"Q\s*{q_num}\s*[\.:)]\s*(.*?)(?=Q\s*[1-3]\s*[\.:)]|$)"
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            questions[f"Q{q_num}"] = match.group(1).strip()
    return questions


def extract_teacher_marks(student_answer_text):
    """Read marks written in the format 'Q1 Teacher Marks: 4 / 5'."""
    teacher_marks = {}
    for q in ("Q1", "Q2", "Q3"):
        pattern = (
            rf"{q}\s*[\.:)]?.*?Teacher\s*Marks\s*:\s*(\d+)\s*/\s*(\d+)"
        )
        match = re.search(
            pattern, student_answer_text, re.IGNORECASE | re.DOTALL
        )
        if match:
            teacher_marks[q] = int(match.group(1))
    return teacher_marks


# ============================================================
# OCR HELPERS
# ============================================================

def read_file_with_ocr(file_path):
    """OCR a PDF or a supported image file."""
    extension = os.path.splitext(file_path)[1].lower()
    extracted_text = []

    if extension == ".pdf":
        if os.path.isdir(POPPLER_PATH):
            pages = convert_from_path(
                file_path, dpi=300, poppler_path=POPPLER_PATH
            )
        else:
            # Works if Poppler is already available on PATH.
            pages = convert_from_path(file_path, dpi=300)

        for page in pages:
            extracted_text.append(pytesseract.image_to_string(page))

    elif extension in (".png", ".jpg", ".jpeg"):
        with Image.open(file_path) as image:
            extracted_text.append(pytesseract.image_to_string(image))

    else:
        raise ValueError("Unsupported file type. Upload a PDF or image.")

    return "\n".join(extracted_text)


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
    if accuracy >= 97:
        return max_marks
    elif accuracy >= 90:
        return round(max_marks * 0.9)
    elif accuracy >= 80:
        return round(max_marks * 0.8)
    elif accuracy >= 70:
        return round(max_marks * 0.7)
    elif accuracy >= 60:
        return round(max_marks * 0.6)
    return round(max_marks * 0.5)


# ============================================================
# FLASK ROUTE
# ============================================================

@app2.route("/", methods=["GET", "POST"])
def home2():
    if request.method == "GET":
        return render_template_string(HTML)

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

    results = []
    MAX_MARKS = 5
    REVALUATION_THRESHOLD = 1

    for q in ("Q1", "Q2", "Q3"):
        if q not in answer_key_questions or q not in student_questions:
            continue

        accuracy = calculate_accuracy(
            answer_key_questions[q], student_questions[q]
        )

        if accuracy >= 97:
            accuracy_status = "97% or higher word match"
        else:
            accuracy_status = "Below 97% word match"

        ai_marks = suggest_marks(accuracy, MAX_MARKS)
        teacher_marks = teacher_marks_data.get(q)

        # If teacher marks were not detected, do not make a comparison
        # against an invented zero; report that marks were not found.
        if teacher_marks is None:
            difference = None
            decision = "TEACHER MARKS NOT FOUND"
        else:
            difference = abs(teacher_marks - ai_marks)
            if difference >= REVALUATION_THRESHOLD:
                decision = "REVALUATION RECOMMENDED"
            else:
                decision = "NO REVALUATION"

        results.append({
            "question": q,
            "accuracy": accuracy,
            "accuracy_status": accuracy_status,
            "teacher_marks": teacher_marks,
            "ai_marks": ai_marks,
            "difference": difference,
            "decision": decision,
        })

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
                    teacher_marks,
                    max_marks,
                    ai_suggested_marks,
                    marks_difference,
                    decision
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    evaluation_id,
                    result["question"],
                    result["accuracy"],
                    result["teacher_marks"],
                    MAX_MARKS,
                    result["ai_marks"],
                    result["difference"],
                    result["decision"],
                ),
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
            f'{result["teacher_marks"]}/{MAX_MARKS}'
            if result["teacher_marks"] is not None else "Not detected"
        )
        difference_display = (
            str(result["difference"])
            if result["difference"] is not None else "N/A"
        )

        table_rows += f"""
        <tr {row_style}>
            <td>{result["question"]}</td>
            <td>{result["accuracy"]}%</td>
            <td>{result["accuracy_status"]}</td>
            <td>{teacher_display}</td>
            <td>{result["ai_marks"]}/{MAX_MARKS}</td>
            <td>{difference_display}</td>
            <td>{result["decision"]}</td>
        </tr>
        """

    if not results:
        table_rows = """
        <tr><td colspan="7">
            No matching Q1/Q2/Q3 sections were detected.
            Check that both documents have clear Q1., Q2. and Q3. headings.
        </td></tr>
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
                <th>97% Check</th>
                <th>Teacher Marks</th>
                <th>Suggested Marks</th>
                <th>Difference</th>
                <th>Decision</th>
            </tr>
            {table_rows}
        </table>

        <p><b>Revaluation threshold:</b> {REVALUATION_THRESHOLD} mark</p>

        <p class="notice">
            This is a preliminary word-sequence matching prototype.
            It does not establish semantic correctness or guarantee 97%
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

        cursor.execute(
            "SELECT * FROM evaluations WHERE id = ?",
            (evaluation_id,)
        )
        evaluation = cursor.fetchone()

        if evaluation is None:
            return "Evaluation not found", 404

        cursor.execute("""
            SELECT question_number, accuracy, teacher_marks,
                   max_marks, ai_suggested_marks,
                   marks_difference, decision
            FROM evaluation_results
            WHERE evaluation_id = ?
            ORDER BY id
        """, (evaluation_id,))

        results = cursor.fetchall()

        return render_template_string("""
            <!DOCTYPE html>
            <html lang="en">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport"
                      content="width=device-width, initial-scale=1.0">
                <title>AI Evaluation Results</title>
                <style>
                    body {
                        font-family: Arial, sans-serif;
                        background: #f3f4f6;
                        padding: 25px;
                    }
                    .container {
                        max-width: 1000px;
                        margin: auto;
                        background: white;
                        padding: 25px;
                        border-radius: 12px;
                    }
                    table {
                        width: 100%;
                        border-collapse: collapse;
                        margin-top: 20px;
                    }
                    th, td {
                        border: 1px solid #ddd;
                        padding: 12px;
                        text-align: center;
                    }
                    th {
                        background: #222;
                        color: white;
                    }
                    .button {
                        display: inline-block;
                        margin-top: 20px;
                        padding: 10px 16px;
                        background: #222;
                        color: white;
                        text-decoration: none;
                        border-radius: 5px;
                    }
                </style>
            </head>
            <body>
                <div class="container">
                    <h1>AI Evaluation Results</h1>

                    <p><b>Evaluation ID:</b> {{ evaluation["id"] }}</p>
                    <p><b>Student:</b> {{ evaluation["student_name"] }}</p>
                    <p><b>Subject:</b> {{ evaluation["subject"] }}</p>

                    {% if results %}
                    <table>
                        <thead>
                            <tr>
                                <th>Question</th>
                                <th>Word Match</th>
                                <th>Teacher Marks</th>
                                <th>AI Suggested Marks</th>
                                <th>Difference</th>
                                <th>Decision</th>
                            </tr>
                        </thead>
                        <tbody>
                            {% for row in results %}
                            <tr>
                                <td>{{ row["question_number"] }}</td>
                                <td>{{ "%.2f"|format(row["accuracy"]) }}%</td>
                                <td>
                                    {{ row["teacher_marks"] }}/{{ row["max_marks"] }}
                                </td>
                                <td>
                                    {{ row["ai_suggested_marks"] }}/{{ row["max_marks"] }}
                                </td>
                                <td>{{ row["marks_difference"] }}</td>
                                <td>{{ row["decision"] }}</td>
                            </tr>
                            {% endfor %}
                        </tbody>
                    </table>
                    {% else %}
                    <p>No saved question results were found.</p>
                    {% endif %}

                    <a href="/history" class="button">
                        Back to History
                    </a>
                </div>
            </body>
            </html>
        """, evaluation=evaluation, results=results)

    finally:
        connection.close()
# ============================================================
# START APP
# ============================================================
if __name__ == "__main__":
    print("AI Answer Verification System starting...")
    print("Open http://127.0.0.1:5000 in your browser.")
    app2.run(debug=True)
