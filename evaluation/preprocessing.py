import re


def clean_text(text):
    """
    Clean text by converting it to lowercase and removing
    question labels, teacher marks, and unnecessary symbols.
    """

    # Step 1: Convert text to lowercase
    text = (text or "").lower()

    # Step 2: Remove teacher marks such as "Teacher Marks: 4/5"
    text = re.sub(
        r"teacher\s*marks\s*:\s*\d+\s*/\s*\d+",
        " ",
        text,
        flags=re.IGNORECASE
    )

    # Step 3: Remove question labels such as Q1:, Q2. or Q3)
    text = re.sub(
        r"\bq\s*[1-3]\s*[.:)]",
        " ",
        text,
        flags=re.IGNORECASE
    )

    # Step 4: Remove punctuation and special characters
    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    # Step 5: Remove extra spaces
    return re.sub(r"\s+", " ", text).strip()


def extract_questions(text):
    """
    Extract Q1, Q2, and Q3 answers from the provided text.
    """

    # Step 1: Create a dictionary to store extracted answers
    questions = {}

    # Step 2: Search for each question
    for number in ("1", "2", "3"):

        pattern = (
            rf"Q\s*{number}\s*[.:)]\s*"
            rf"(.*?)(?=Q\s*[1-3]\s*[.:)]|$)"
        )

        match = re.search(
            pattern,
            text or "",
            flags=re.IGNORECASE | re.DOTALL
        )

        # Step 3: Save the extracted answer
        if match:
            questions[f"Q{number}"] = match.group(1).strip()

    # Step 4: Return the extracted answers
    return questions

def extract_teacher_marks(text):
    """
    Dynamically extract teacher-awarded marks and maximum marks
    for all questions (Q1 to Qn).
    """

    found = {}

    # Step 1: Identify every question section
    question_pattern = (
        r"(?im)^\s*(Q\s*\d+)\s*[.:)]"
        r"(.*?)"
        r"(?=^\s*Q\s*\d+\s*[.:)]|\Z)"
    )

    question_matches = re.finditer(
        question_pattern,
        text or "",
        re.DOTALL
    )

    # Step 2: Extract awarded and maximum marks
    marks_pattern = (
        r"Teacher\s*Marks\s*:\s*"
        r"(\d+(?:\.\d+)?)\s*/\s*"
        r"(\d+(?:\.\d+)?)"
    )

    for question_match in question_matches:

        question = re.sub(
            r"\s+", "", question_match.group(1)
        ).upper()

        question_text = question_match.group(2)

        marks_match = re.search(
            marks_pattern,
            question_text,
            re.IGNORECASE
        )

        if marks_match:
            found[question] = {
                "awarded": float(marks_match.group(1)),
                "maximum": float(marks_match.group(2))
            }

    return found