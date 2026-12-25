import re

def extract_questions(text):
    questions = {}

    pattern = (
        r"(?im)^\s*"
        r"(?:Q(?:UESTION|UE)?\.?\s*)?"
        r"(\d+)"
        r"\s*[.:)]\s*"
        r"(.*?)"
        r"(?=^\s*(?:Q(?:UESTION|UE)?\.?\s*)?\d+\s*[.:)]|\Z)"
    )

    matches = re.finditer(pattern, text or "", re.DOTALL)

    for match in matches:
        question_number = "Q" + match.group(1)
        question_answer = match.group(2).strip()

        if question_answer:
            questions[question_number] = question_answer

    return questions


sample = """
Q1. Explain SDLC.
SDLC is a software development process.

Question 2: Explain testing.
Testing checks software quality.

Que 3: Define database.
A database stores information.

4. Explain Python.
Python is a programming language.

5) Explain Java.
Java is an object-oriented language.
"""

result = extract_questions(sample)

print("TOTAL QUESTIONS:", len(result))

for question, answer in result.items():
    print(question, ":", answer)