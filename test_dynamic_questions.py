import re


def extract_questions(text):
    """
    Dynamically extract Q1, Q2, Q3 ... Qn.
    No fixed question limit.
    """

    questions = {}

    pattern = (
        r"(?im)^\s*(Q\s*\d+)\s*[.:)]\s*"
        r"(.*?)"
        r"(?=^\s*Q\s*\d+\s*[.:)]|\Z)"
    )

    matches = re.finditer(pattern, text or "", re.DOTALL)

    for match in matches:
        question_number = re.sub(
            r"\s+", "", match.group(1)
        ).upper()

        question_answer = match.group(2).strip()

        questions[question_number] = question_answer

    return questions


# Enter any number of questions here
answer_text = """
Q1. Explain software engineering.

Q2. Explain the software development life cycle.

Q3. Differentiate between black-box and white-box testing.

Q4. Explain requirement engineering.

Q5. What is software testing?

Q6. Explain agile methodology.

Q7. What is database management?

Q8. Explain the waterfall model.

Q9. What is system design?

Q10. Explain software maintenance.

Q11. Describe object-oriented programming.

Q12. Explain the importance of software quality.

"""


# Extract all questions dynamically
extracted_questions = extract_questions(answer_text)


# Display results
print("\n========== DYNAMIC QUESTION EXTRACTION ==========")

for question, answer in extracted_questions.items():
    print(f"\n{question}:")
    print(answer)

print("\n==============================================")
print("Total questions detected:", len(extracted_questions))
print("Dynamic extraction test completed successfully!")