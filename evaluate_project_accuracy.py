# ============================================================
# AI ANSWER VERIFICATION SYSTEM - EVALUATION
# Evaluates:
# 1. Word Matching
# 2. MiniLM Semantic Similarity
# 3. RAG + LLM Marks
# ============================================================

import re
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from sentence_transformers import util

from evaluation.semantic_similarity import model
from evaluation.rag_evaluation import evaluate_with_rag


# ============================================================
# TEST DATASET
# Actual labels:
# 1 = Similar meaning
# 0 = Not similar
#
# Teacher marks are manually assigned reference marks.
# ============================================================

evaluation_data = [

    {
        "question": "Explain software testing.",
        "answer_key": "Software testing is the process of evaluating software to identify defects and verify that it meets specified requirements.",
        "student_answer": "Software testing is the process of checking software to find defects and ensure that it meets requirements.",
        "similarity_label": 1,
        "word_match_label": 0,
        "teacher_marks": 2,
        "max_marks": 2
    },

    {
        "question": "Explain software testing.",
        "answer_key": "Software testing identifies defects and checks whether software meets requirements.",
        "student_answer": "Software testing is used to find errors and check the correctness of software.",
        "similarity_label": 1,
        "word_match_label": 1,
        "teacher_marks": 2,
        "max_marks": 2
    },

    {
        "question": "Explain database normalization.",
        "answer_key": "Database normalization organizes data into tables to reduce redundancy and improve data integrity.",
        "student_answer": "Normalization separates data into structured tables to minimize duplicate data.",
        "similarity_label": 1,
        "word_match_label": 1,
        "teacher_marks": 2,
        "max_marks": 2
    },

    {
        "question": "Explain SDLC.",
        "answer_key": "The software development life cycle consists of planning, analysis, design, implementation, testing and maintenance.",
        "student_answer": "SDLC is the process of developing software through different stages.",
        "similarity_label": 1,
        "word_match_label": 1,
        "teacher_marks": 2,
        "max_marks": 2
    },

    {
        "question": "Explain operating system.",
        "answer_key": "An operating system manages hardware resources and provides services to application programs.",
        "student_answer": "Photosynthesis converts sunlight into chemical energy in plants.",
        "similarity_label": 0,
        "word_match_label": 1,
        "teacher_marks": 0,
        "max_marks": 2
    },

    {
        "question": "Explain database normalization.",
        "answer_key": "Database normalization reduces redundancy and improves data integrity.",
        "student_answer": "A computer network connects multiple devices for communication.",
        "similarity_label": 0,
        "word_match_label": 1,
        "teacher_marks": 0,
        "max_marks": 2
    },

    {
        "question": "Explain software engineering.",
        "answer_key": "Software engineering applies systematic engineering principles to software development.",
        "student_answer": "The CPU executes instructions and processes data.",
        "similarity_label": 0,
        "word_match_label": 1,
        "teacher_marks": 0,
        "max_marks": 2
    },

    {
        "question": "Explain computer networks.",
        "answer_key": "A computer network connects computers and devices to share information and resources.",
        "student_answer": "Water evaporates and condenses to form precipitation.",
        "similarity_label": 0,
        "word_match_label": 1,
        "teacher_marks": 0,
        "max_marks": 2
    }

]


# ============================================================
# WORD MATCHING
# ============================================================

def calculate_word_match(answer_key, student_answer):

    key_words = re.findall(
        r'\b\w+\b',
        answer_key.lower()
    )

    student_words = re.findall(
        r'\b\w+\b',
        student_answer.lower()
    )

    if not key_words:
        return 0.0

    matched_words = sum(
        1 for word in key_words
        if word in student_words
    )

    return (matched_words / len(key_words)) * 100


# ============================================================
# CLASSIFICATION LABELS
# ============================================================

def classify_word_match(score):

    return 1 if score >= 90 else 0


# ============================================================
# MINILM SEMANTIC SIMILARITY
# ============================================================

def calculate_semantic_similarity(
    answer_key,
    student_answer
):

    embeddings = model.encode(
        [answer_key, student_answer],
        convert_to_tensor=True
    )

    similarity = util.cos_sim(
        embeddings[0],
        embeddings[1]
    ).item()

    return similarity


# Demonstration threshold.
# This is NOT a scientifically validated threshold.
MINILM_THRESHOLD = 0.75


def classify_semantic_similarity(score):

    return 1 if score >= MINILM_THRESHOLD else 0

# ============================================================
# SEPARATE WORD MATCHING TEST DATASET
# 1 = Meets 90% word-match criterion
# 0 = Does not meet 90% word-match criterion
# ============================================================

word_matching_test_data = [

    {
        "answer_key": "Software testing identifies defects in software.",
        "student_answer": "Software testing identifies defects in software.",
        "expected_label": 1
    },

    {
        "answer_key": "Database normalization reduces data redundancy.",
        "student_answer": "Database normalization reduces data redundancy.",
        "expected_label": 1
    },

    {
        "answer_key": "An operating system manages hardware resources.",
        "student_answer": "An operating system manages hardware resources.",
        "expected_label": 1
    },

    {
        "answer_key": "Computer networks connect devices to share resources.",
        "student_answer": "Photosynthesis converts sunlight into chemical energy.",
        "expected_label": 0
    },

    {
        "answer_key": "Software testing identifies defects and verifies requirements.",
        "student_answer": "Software testing checks software.",
        "expected_label": 0
    },

    {
        "answer_key": "Database normalization organizes tables to reduce redundancy.",
        "student_answer": "Database normalization organizes tables to reduce redundancy.",
        "expected_label": 1
    },

    {
        "answer_key": "An operating system manages hardware and software resources.",
        "student_answer": "An operating system manages resources.",
        "expected_label": 0
    },

    {
        "answer_key": "Computer networks allow devices to communicate and share resources.",
        "student_answer": "Computer networks allow devices to communicate and share resources.",
        "expected_label": 1
    }
]
# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    word_match_actual = []
    word_match_predicted = []

    semantic_actual = []
    semantic_predicted = []

    teacher_marks_list = []
    ai_marks_list = []

    total_absolute_error = 0
    exact_agreement = 0
    within_one_mark = 0

    print("\n")
    print("=" * 70)
    print("AI ANSWER VERIFICATION SYSTEM - EVALUATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Evaluate each answer pair
    # --------------------------------------------------------

    for index, item in enumerate(evaluation_data, start=1):

        print(f"\nTEST CASE {index}")
        print("-" * 50)

        # WORD MATCHING

        word_score = calculate_word_match(
            item["answer_key"],
            item["student_answer"]
        )

        word_prediction = classify_word_match(
            word_score
        )

        word_match_actual.append(
            item["word_match_label"]
        )

        word_match_predicted.append(
            word_prediction
        )

        print(
            f"Word Match: {word_score:.2f}%"
        )


        # MINILM

        semantic_score = calculate_semantic_similarity(
            item["answer_key"],
            item["student_answer"]
        )

        semantic_prediction = classify_semantic_similarity(
            semantic_score
        )

        semantic_actual.append(
            item["similarity_label"]
        )

        semantic_predicted.append(
            semantic_prediction
        )

        print(
            f"MiniLM Similarity: {semantic_score:.4f}"
        )

        print(
            "MiniLM Classification:",
            "SIMILAR" if semantic_prediction == 1
            else "NOT SIMILAR"
        )


        # RAG + LLM MARKS

        result = evaluate_with_rag(
            item["answer_key"],
            item["student_answer"],
            item["max_marks"],
            item["question"]
        )

        ai_marks = result.get(
            "suggested_marks"
        )

        teacher_marks = item["teacher_marks"]

        print(
            f"Teacher Marks: {teacher_marks}/{item['max_marks']}"
        )

        print(
            f"AI Marks: {ai_marks}/{item['max_marks']}"
        )

        if ai_marks is not None:

            teacher_marks_list.append(
                teacher_marks
            )

            ai_marks_list.append(
                ai_marks
            )

            error = abs(
                teacher_marks - ai_marks
            )

            total_absolute_error += error

            if error == 0:
                exact_agreement += 1

            if error <= 1:
                within_one_mark += 1

        else:

            print(
                "AI marks could not be extracted."
            )

        # --------------------------------------------------------
    # Evaluate separate Word Matching dataset
    # --------------------------------------------------------

    word_match_actual = []
    word_match_predicted = []

    for item in word_matching_test_data:

        score = calculate_word_match(
            item["answer_key"],
            item["student_answer"]
        )

        prediction = classify_word_match(score)

        word_match_actual.append(
            item["expected_label"]
        )

        word_match_predicted.append(
            prediction
        )
    # ========================================================
    # WORD MATCHING REPORT
    # ========================================================

    print("\n")
    print("=" * 70)
    print("WORD MATCHING CLASSIFICATION REPORT")
    print("=" * 70)

    print(
        classification_report(
            word_match_actual,
            word_match_predicted,
            labels=[0, 1],
            target_names=[
                "Not Similar",
                "Similar"
            ],
            zero_division=0
        )
    )

    print("Word Matching Confusion Matrix:")
    print(
        confusion_matrix(
            word_match_actual,
            word_match_predicted,
            labels=[0, 1]
        )
    )

    print(
        "Word Matching Accuracy:",
        f"{accuracy_score(word_match_actual, word_match_predicted) * 100:.2f}%"
    )


    # ========================================================
    # MINILM REPORT
    # ========================================================

    print("\n")
    print("=" * 70)
    print("MINILM SEMANTIC SIMILARITY CLASSIFICATION REPORT")
    print("=" * 70)

    print(
        classification_report(
            semantic_actual,
            semantic_predicted,
            labels=[0, 1],
            target_names=[
                "Not Similar",
                "Similar"
            ],
            zero_division=0
        )
    )

    print("MiniLM Confusion Matrix:")
    print(
        confusion_matrix(
            semantic_actual,
            semantic_predicted,
            labels=[0, 1]
        )
    )

    print(
        "MiniLM Accuracy:",
        f"{accuracy_score(semantic_actual, semantic_predicted) * 100:.2f}%"
    )


    # ========================================================
    # RAG + LLM MARKS EVALUATION
    # ========================================================

    print("\n")
    print("=" * 70)
    print("RAG + LLM MARKS EVALUATION")
    print("=" * 70)

    if teacher_marks_list:

        total_questions = len(
            teacher_marks_list
        )

        mae = (
            total_absolute_error
            / total_questions
        )

        exact_percentage = (
            exact_agreement
            / total_questions
        ) * 100

        within_one_percentage = (
            within_one_mark
            / total_questions
        ) * 100

        print(
            f"Evaluated Questions: {total_questions}"
        )

        print(
            f"Mean Absolute Error (MAE): {mae:.2f} marks"
        )

        print(
            f"Exact Agreement: {exact_percentage:.2f}%"
        )

        print(
            f"Within 1 Mark Agreement: {within_one_percentage:.2f}%"
        )

    else:

        print(
            "No valid AI marks were available."
        )


    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n")
    print("=" * 70)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 70)

    print(
        f"Word Matching Accuracy: "
        f"{accuracy_score(word_match_actual, word_match_predicted) * 100:.2f}%"
    )

    print(
        f"MiniLM Accuracy: "
        f"{accuracy_score(semantic_actual, semantic_predicted) * 100:.2f}%"
    )

    if teacher_marks_list:

        print(
            f"Marks MAE: {mae:.2f}"
        )

        print(
            f"Exact Marks Agreement: {exact_percentage:.2f}%"
        )

        print(
            f"Within 1 Mark Agreement: {within_one_percentage:.2f}%"
        )

    print("\nEvaluation completed.")


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":
    main()