import re
import requests

from evaluation.semantic_similarity import model
from sentence_transformers import util


OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "llama3.2:3b"


# STEP 1: Extract sentences from any answer key

def split_into_sentences(text):

    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    sentences = re.split(
        r'(?<=[.!?])\s+',
        text
    )

    return [
        sentence.strip()
        for sentence in sentences
        if len(sentence.split()) >= 3
    ]


# STEP 2: Retrieve relevant content

def retrieve_relevant_content(
    answer_key,
    student_answer,
    question_text=""
):

    if not answer_key.strip() or not student_answer.strip():
        return None

    sentences = split_into_sentences(answer_key)

    if not sentences:
        return None

    # Use student answer if question_text is only Q1, Q2, etc.
    # Combine the question and student answer for better concept retrieval
    query = f"{question_text} {student_answer}".strip()

    if re.fullmatch(r"Q\d+", question_text.strip(), re.IGNORECASE):
        query = student_answer.strip()

    query_embedding = model.encode(
        query,
        convert_to_tensor=True
    )

    sentence_embeddings = model.encode(
        sentences,
        convert_to_tensor=True
    )

    similarities = util.cos_sim(
        query_embedding,
        sentence_embeddings
    )[0]

    top_results = similarities.topk(
        k=min(5, len(sentences))
    )

    retrieved_sentences = [
        sentences[index]
        for index in top_results.indices.tolist()
    ]

    best_similarity = top_results.values[0].item()

    return {
        "context": "\n".join(retrieved_sentences),
        "similarity": round(best_similarity, 4)
    }


# STEP 3: Evaluate using Llama 3.2

def evaluate_with_rag(
    answer_key,
    student_answer,
    max_marks=5,
    question_text=""
):

    retrieved = retrieve_relevant_content(
        answer_key,
        student_answer,
        question_text
    )

    if not retrieved:
        return {
            "error": "No relevant answer content found"
        }

    prompt = f"""
You are an AI assistant helping teachers evaluate
descriptive examination answers.

QUESTION:
{question_text}

RELEVANT REFERENCE CONTENT:
{retrieved['context']}

COMPLETE STUDENT ANSWER:
{student_answer}

MAXIMUM MARKS: {max_marks}

EVALUATION RULES:

1. Read the question, reference content and complete
   student answer carefully.

2. Identify the important concepts in the reference
   content that are relevant to the question.

3. Evaluate each important reference concept separately.

4. For every reference concept, identify specific evidence
   from the student's answer.

5. Compare meanings rather than exact words or phrases.

6. Recognize synonyms, paraphrases and technically
   correct alternative explanations.

7. Classify each concept as:
   - PRESENT: Clearly demonstrated correctly.
   - PARTIAL: Partially demonstrated.
   - MISSING: Not demonstrated.
   - INCORRECT: Incorrectly demonstrated.

8. Do not classify a concept as PRESENT without
   supporting evidence from the student's answer.

9. Do not classify a concept as MISSING if the student
   has correctly demonstrated it using different wording.

10. Recognize conceptually equivalent descriptions
    when technically appropriate.
    Examples:
    - Identifying defects = finding errors.
    - Requirements collection may demonstrate analysis.
    - Building software may demonstrate implementation.
    - Checking software for errors may demonstrate testing.
    - Maintaining software may demonstrate maintenance.

11. Determine the suggested marks based on the concepts
    actually demonstrated, their correctness and their
    completeness.

12. Ensure the suggested marks are consistent with
    the identified concepts and the maximum marks.

13. Do not deduct marks for a concept that you have
    classified as PRESENT.

14. If a concept is classified as MISSING or INCORRECT,
    explain the deduction in the feedback.

15. If all important concepts are correctly demonstrated,
    do not deduct marks for merely different wording
    or lack of unnecessary elaboration.

16. Do not invent facts or award marks for incorrect
    statements.

17. Ensure CONCEPTS_PRESENT, MISSING_CONCEPTS,
    FEEDBACK and SUGGESTED_MARKS are consistent
    with one another.

18. The teacher makes the final grading decision.



IMPORTANT OUTPUT FORMAT:

Return the result in exactly this format.

SUGGESTED_MARKS: [numerical marks]
CONCEPTS_PRESENT: [correctly covered concepts]
MISSING_CONCEPTS: [missing concepts or None]
FEEDBACK: [brief explanation]

IMPORTANT:
- The first line MUST start with SUGGESTED_MARKS:
- Give only a numerical value after SUGGESTED_MARKS:
- Marks must be between 0 and {max_marks}.
- Do not add text before the first line.
- The teacher makes the final grading decision.
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0,
                "seed": 42
           }
        },
        timeout=180
    )

    response.raise_for_status()

    result = response.json()

    llm_feedback = result["response"]

    # STEP 4: Extract suggested marks from LLM response

    marks_match = re.search(
        r"SUGGESTED_MARKS:\s*(\d+(?:\.\d+)?)",
        llm_feedback,
        re.IGNORECASE
    )

    suggested_marks = None

    if marks_match:

        extracted_marks = float(marks_match.group(1))

        if 0 <= extracted_marks <= max_marks:
            suggested_marks = extracted_marks

    # STEP 5: Return evaluation results

    return {
        "semantic_similarity": retrieved["similarity"],
        "retrieved_context": retrieved["context"],
        "llm_feedback": llm_feedback,
        "suggested_marks": suggested_marks
    }