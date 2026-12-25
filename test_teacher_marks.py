import re

def extract_teacher_marks(student_answer_text):

    teacher_marks = {}

    heading = (
        r"^\s*(?:Q(?:UESTION|UE)?\s*\.?\s*)?"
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
        r"T\w{2,8}\s+M\w{2,8}\s*[:;]?\s*"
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

        if mark_match:
            teacher_marks[question] = {
                "awarded": float(mark_match.group(1)),
                "maximum": float(mark_match.group(2))
            }

    return teacher_marks


test_text = """
Q1. Explain SDLC.
Teachen Monks: 4/5

Q2. Explain testing.
Teacher Marks: 3/5

Q.5 Explain compiler.
Teachere Moxks: 2/5
"""

print("========== OCR MARKS TEST ==========")

result = extract_teacher_marks(test_text)

print(result)

print("TOTAL QUESTIONS:", len(result))

print("====================================")