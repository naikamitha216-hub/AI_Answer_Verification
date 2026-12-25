from flask import Flask, request, render_template_string
import os
POPPLER_PATH = r"C:\Users\Amitha\OneDrive\Documents\Poppler\poppler-26.09.0\Library\bin"
import re
import pytesseract
from pdf2image import convert_from_path
from difflib import SequenceMatcher
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# ============================================================
# FLASK APP
# ============================================================

app2 = Flask(__name__)

UPLOAD_FOLDER = "/content/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ============================================================
# UPLOAD PAGE
# ============================================================

HTML = """
<!DOCTYPE html>
<html>

<head>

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

        h1 {
            text-align: center;
        }

        input {
            margin: 10px 0;
        }

        button {
            padding: 12px 20px;
            background: black;
            color: white;
            border: none;
            cursor: pointer;
        }

    </style>

</head>


<body>

<div class="container">

    <h1>
        AI-Assisted Answer Verification System
    </h1>

    <p>
        Upload the Answer Key and Student Answer Sheet
    </p>


    <form method="POST"
          enctype="multipart/form-data">


        <label>
            <b>Answer Key:</b>
        </label>

        <br>

        <input
            type="file"
            name="answer_key"
            accept=".pdf,.png,.jpg,.jpeg"
            required
        >


        <br><br>


        <label>
            <b>Student Answer Sheet:</b>
        </label>

        <br>

        <input
            type="file"
            name="student_sheet"
            accept=".pdf,.png,.jpg,.jpeg"
            required
        >


        <br><br>


        <button type="submit">
            START EVALUATION
        </button>


    </form>

</div>

</body>

</html>
"""


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):

    text = text.lower()

    # Remove question numbers
    text = re.sub(
        r'q[1-3]\.',
        ' ',
        text
    )

    # Remove teacher marks
    text = re.sub(
        r'teacher marks:.*',
        ' ',
        text,
        flags=re.IGNORECASE
    )

    # Remove special characters
    text = re.sub(
        r'[^a-z0-9\s]',
        ' ',
        text
    )

    # Remove extra spaces
    text = re.sub(
        r'\s+',
        ' ',
        text
    )

    return text.strip()


# ============================================================
# QUESTION EXTRACTION
# ============================================================

def extract_questions(text):

    questions = {}

    for q_num in ["1", "2", "3"]:

        match = re.search(
            rf"Q{q_num}\..*?(?=Q[1-3]\.|$)",
            text,
            re.DOTALL
        )

        if match:

            questions[f"Q{q_num}"] = (
                match.group(0).strip()
            )

    return questions


# ============================================================
# WORD-BY-WORD ACCURACY
# ============================================================

def calculate_accuracy(
    key_text,
    student_text
):

    key_words = clean_text(
        key_text
    ).split()

    student_words = clean_text(
        student_text
    ).split()


    if len(key_words) == 0:

        return 0


    matcher = SequenceMatcher(
        None,
        key_words,
        student_words
    )


    matching_words = 0


    for tag, i1, i2, j1, j2 in matcher.get_opcodes():

        if tag == "equal":

            matching_words += (
                i2 - i1
            )


    accuracy = (
        matching_words /
        len(key_words)
    ) * 100


    return round(
        accuracy,
        2
    )


# ============================================================
# AI / RULE-BASED MARK SUGGESTION
# ============================================================

def suggest_marks(
    accuracy,
    max_marks
):

    if accuracy >= 97:

        return max_marks

    elif accuracy >= 90:

        return round(
            max_marks * 0.9
        )

    elif accuracy >= 80:

        return round(
            max_marks * 0.8
        )

    elif accuracy >= 70:

        return round(
            max_marks * 0.7
        )

    elif accuracy >= 60:

        return round(
            max_marks * 0.6
        )

    else:

        return round(
            max_marks * 0.5
        )


# ============================================================
# TEACHER MARK EXTRACTION
# ============================================================

def extract_teacher_marks(
    student_answer_text
):

    teacher_marks = {}

    for q in ["Q1", "Q2", "Q3"]:

        match = re.search(
            rf"{q}.*?Teacher Marks:\s*(\d+)\s*/\s*(\d+)",
            student_answer_text,
            re.DOTALL | re.IGNORECASE
        )

        if match:

            teacher_marks[q] = int(
                match.group(1)
            )

    return teacher_marks


# ============================================================
# FLASK ROUTE
# ============================================================

@app2.route(
    "/",
    methods=["GET", "POST"]
)

def home2():

    # ========================================================
    # SHOW UPLOAD PAGE
    # ========================================================

    if request.method == "GET":

        return render_template_string(
            HTML
        )


    # ========================================================
    # GET UPLOADED FILES
    # ========================================================

    answer_key = request.files.get(
        "answer_key"
    )

    student_sheet = request.files.get(
        "student_sheet"
    )


    if not answer_key or not student_sheet:

        return """
        <h2>
            Please upload both files.
        </h2>

        <a href="/">
            Go Back
        </a>
        """


    # ========================================================
    # SAVE FILES
    # ========================================================

    answer_key_path = os.path.join(
        UPLOAD_FOLDER,
        answer_key.filename
    )

    student_sheet_path = os.path.join(
        UPLOAD_FOLDER,
        student_sheet.filename
    )


    answer_key.save(
        answer_key_path
    )

    student_sheet.save(
        student_sheet_path
    )


    # ========================================================
    # PDF → IMAGE
    # ========================================================

    key_pages = convert_from_path(
        answer_key_path,
        dpi=300,
        poppler_path=POPPLER_PATH
    )

    student_pages = convert_from_path(
        student_sheet_path,
        dpi=300,
        poppler_path=POPPLER_PATH
    )


    # ========================================================
    # OCR - ANSWER KEY
    # ========================================================

    answer_key_text = ""


    for page in key_pages:

        answer_key_text += (
            pytesseract.image_to_string(
                page
            )
        )


    # ========================================================
    # OCR - STUDENT ANSWER
    # ========================================================

    student_answer_text = ""


    for page in student_pages:

        student_answer_text += (
            pytesseract.image_to_string(
                page
            )
        )


    # ========================================================
    # EXTRACT QUESTIONS
    # ========================================================

    answer_key_questions = extract_questions(
        answer_key_text
    )

    student_questions = extract_questions(
        student_answer_text
    )


    # ========================================================
    # EXTRACT TEACHER MARKS
    # ========================================================

    teacher_marks_data = extract_teacher_marks(
        student_answer_text
    )


    # ========================================================
    # EVALUATION
    # ========================================================

    results = []


    # Maximum mark for each question
    MAX_MARKS = 5


    # ========================================================
    # REVALUATION THRESHOLD
    # ========================================================
    #
    # A difference of 1 mark or more between
    # teacher marks and AI suggested marks
    # will recommend revaluation.
    #
    # This threshold is configurable.
    # ========================================================

    REVALUATION_THRESHOLD = 1


    # ========================================================
    # PROCESS EACH QUESTION
    # ========================================================

    for q in ["Q1", "Q2", "Q3"]:


        # ----------------------------------------------------
        # CHECK WHETHER QUESTION EXISTS
        # ----------------------------------------------------

        if (
            q not in answer_key_questions
            or
            q not in student_questions
        ):

            continue


        # ----------------------------------------------------
        # CALCULATE ACCURACY
        # ----------------------------------------------------

        accuracy = calculate_accuracy(

            answer_key_questions[q],

            student_questions[q]

        )


        # ----------------------------------------------------
        # 97% CHECK
        # ----------------------------------------------------

        if accuracy >= 97:

            accuracy_status = (
                "Above 97% - Match Accepted"
            )

        else:

            accuracy_status = (
                "Below 97% - Further Evaluation Required"
            )


        # ----------------------------------------------------
        # AI SUGGESTED MARKS
        # ----------------------------------------------------

        ai_marks = suggest_marks(

            accuracy,

            MAX_MARKS

        )


        # ----------------------------------------------------
        # TEACHER MARKS
        # ----------------------------------------------------

        teacher_marks = teacher_marks_data.get(
            q,
            0
        )


        # ----------------------------------------------------
        # DIFFERENCE
        # ----------------------------------------------------

        difference = abs(
            teacher_marks - ai_marks
        )


        # ----------------------------------------------------
        # REVALUATION DECISION
        # ----------------------------------------------------

        if difference >= REVALUATION_THRESHOLD:

            decision = (
                "REVALUATION RECOMMENDED"
            )

        else:

            decision = (
                "NO REVALUATION"
            )


        # ----------------------------------------------------
        # STORE RESULT
        # ----------------------------------------------------

        results.append({

            "question": q,

            "accuracy": accuracy,

            "accuracy_status":
                accuracy_status,

            "teacher_marks":
                teacher_marks,

            "ai_marks":
                ai_marks,

            "difference":
                difference,

            "decision":
                decision

        })


    # ========================================================
    # CREATE RESULT TABLE
    # ========================================================

    table_rows = ""


    for result in results:


        if (
            result["decision"]
            ==
            "REVALUATION RECOMMENDED"
        ):

            decision_style = """
            style="
                background:#ffdddd;
                font-weight:bold;
            "
            """

        else:

            decision_style = """
            style="
                background:#ddffdd;
            "
            """


        table_rows += f"""

        <tr>

            <td>
                {result["question"]}
            </td>

            <td>
                {result["accuracy"]}%
            </td>

            <td>
                {result["accuracy_status"]}
            </td>

            <td>
                {result["teacher_marks"]}/5
            </td>

            <td>
                {result["ai_marks"]}/5
            </td>

            <td>
                {result["difference"]}
            </td>

            <td {decision_style}>
                {result["decision"]}
            </td>

        </tr>

        """


    # ========================================================
    # RESULT PAGE
    # ========================================================

    return f"""

    <!DOCTYPE html>

    <html>


    <head>

        <title>
            Evaluation Result
        </title>


        <style>

            body {{

                font-family: Arial;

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


            th,
            td {{

                border: 1px solid #ccc;

                padding: 12px;

                text-align: center;

            }}


            th {{

                background: #222;

                color: white;

            }}


            pre {{

                white-space: pre-wrap;

                background: #f0f0f0;

                padding: 15px;

            }}

        </style>

    </head>


    <body>


    <div class="container">


        <h1>
            AI-Assisted Answer Verification Result
        </h1>


        <h2>
            Questions Extracted
        </h2>


        <p>
            <b>Answer Key:</b>
            {list(answer_key_questions.keys())}
        </p>


        <p>
            <b>Student Answer Sheet:</b>
            {list(student_questions.keys())}
        </p>


        <hr>


        <h2>
            Evaluation Results
        </h2>


        <table>


            <tr>

                <th>
                    Question
                </th>

                <th>
                    Accuracy
                </th>

                <th>
                    97% Check
                </th>

                <th>
                    Teacher Marks
                </th>

                <th>
                    AI Suggested Marks
                </th>

                <th>
                    Difference
                </th>

                <th>
                    Decision
                </th>

            </tr>


            {table_rows}


        </table>


        <br>


        <p>
            <b>Revaluation Threshold:</b>
            {REVALUATION_THRESHOLD} mark
        </p>


        <hr>


        <h2>
            Answer Key OCR Text
        </h2>


        <pre>
{answer_key_text}
        </pre>


        <hr>


        <h2>
            Student Answer OCR Text
        </h2>


        <pre>
{student_answer_text}
        </pre>


        <br>


        <a href="/">
            ← Upload Again
        </a>


    </div>


    </body>

    </html>

    """


# ============================================================
# COMPLETION MESSAGE
# ============================================================

print(
    "✅ Complete Flask AI Answer Verification System created!"
)

print(
    "Features: Upload → OCR → Questions → "
    "97% Accuracy → AI Marks → Teacher Marks → "
    "Difference → Revaluation"
)

print(
    "Revaluation threshold: 1 mark"
)
if __name__ == "__main__":
    app2.run(debug=True)