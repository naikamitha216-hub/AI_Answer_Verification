from evaluation.rag_evaluation import evaluate_with_rag
from evaluation.semantic_similarity import model
from sentence_transformers import util


answer_key = """
Software testing is the process of identifying defects and errors in software applications.
It helps detect failures and ensures that the software functions correctly.

Software testing verifies whether the software meets specified requirements and produces the expected results.
It checks whether the application behaves according to its intended functionality.

Software testing improves software quality by identifying problems before release.
It helps ensure that the application is reliable, functional and free from major defects.
"""

student_answer = """
Software testing identifies defects and errors in applications, detects failures, checks whether the software meets requirements and produces expected results, verifies that the application functions as intended, and improves software quality by finding problems before release to ensure reliability and correct functionality.
"""

question = "Explain software testing."

max_marks = 5

similarity = util.cos_sim(
    model.encode(answer_key, convert_to_tensor=True),
    model.encode(student_answer, convert_to_tensor=True)
).item()

result = evaluate_with_rag(
    answer_key,
    student_answer,
    max_marks,
    question
)

print("\n========== SHORT ANSWER TEST ==========\n")

print("ANSWER KEY (3 PARAGRAPHS):\n")
print(answer_key)

print("\nSTUDENT ANSWER (1 PARAGRAPH):\n")
print(student_answer)

print("\nSEMANTIC SIMILARITY:")
print(round(similarity, 4))

print("\nLLM FEEDBACK:")
print(result)

print("\n======================================")