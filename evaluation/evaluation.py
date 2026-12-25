from .accuracy import calculate_accuracy
from .preprocessing import extract_questions, extract_teacher_marks
from .revaluation import suggest_marks, decide_revaluation
from .semantic_similarity import calculate_semantic_similarity


def evaluate_texts(answer_key_text, student_text, max_marks=5, threshold=1):
    """
    Evaluate descriptive answers using word matching and semantic similarity.

    Supports:
    1. Dynamic question extraction (Q1 to Qn).
    2. Dynamic teacher marks extraction.
    3. Different maximum marks for each question.
    4. Teacher marks vs AI-suggested marks comparison.
    5. Revaluation recommendations.

    AI-suggested marks are preliminary estimates, not final grades.
    A teacher must review the answer before changing any marks.
    """

    # Step 1: Extract all questions from the answer key.
    keys = extract_questions(answer_key_text)

    # Step 2: Extract all questions from the student's answer sheet.
    student = extract_questions(student_text)

    # Step 3: Extract teacher-awarded marks and maximum marks.
    teacher_marks = extract_teacher_marks(student_text)

    # Step 4: Create a list to store evaluation results.
    results = []

    # Step 5: Dynamically evaluate all questions (Q1 to Qn).
    for question in keys:

        # Skip questions missing from the student's answer sheet.
        if question not in student:
            continue

        answer_key = keys[question]
        student_answer = student[question]

        # Step 6: Retrieve teacher marks and question maximum marks.
        teacher_data = teacher_marks.get(question, {})

        if isinstance(teacher_data, dict):

            teacher = teacher_data.get("awarded")

            question_max_marks = teacher_data.get("maximum")

            # Use default maximum marks if not available.
            if question_max_marks is None or question_max_marks <= 0:
                question_max_marks = max_marks

        else:
            teacher = teacher_data
            question_max_marks = max_marks

        # Step 7: Calculate word-matching percentage.
        accuracy = calculate_accuracy(
            answer_key,
            student_answer
        )

        # Step 8: Calculate semantic similarity.
        semantic_similarity = calculate_semantic_similarity(
            answer_key,
            student_answer
        )

        # Step 9: Suggest marks using question-specific maximum marks.
        suggested_marks = suggest_marks(
            accuracy,
            question_max_marks
        )

        # Step 10: Compare teacher marks and AI-suggested marks.
        difference, decision = decide_revaluation(
            teacher,
            suggested_marks,
            threshold
        )

        # Step 11: Store results for this question.
        results.append({
            "question": question,
            "accuracy": accuracy,
            "accuracy_status": (
                "90% or higher word match"
                if accuracy >= 90
                else "Below 90% word match"
            ),
            "semantic_similarity": semantic_similarity,
            "teacher_marks": teacher,
            "max_marks": question_max_marks,
            "ai_marks": suggested_marks,
            "difference": difference,
            "decision": decision
        })

    # Step 12: Return all question results.
    return results