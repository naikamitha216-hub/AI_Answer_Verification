from evaluation.rag_evaluation import evaluate_with_rag


answer_key = """
The Software Development Life Cycle consists of different
phases that guide the development of software, including
planning, analysis, design, implementation, testing and maintenance.
"""


student_answer = """
Software is developed through stages. First the requirements
are collected, then the system is designed, built, checked
for errors and maintained.
"""


result = evaluate_with_rag(
    answer_key=answer_key,
    student_answer=student_answer,
    max_marks=5,
    question_text="Explain the Software Development Life Cycle."
)


print("\n========== CONCEPT RECOGNITION TEST 3 ==========\n")

print("ANSWER KEY:")
print(answer_key)

print("\nSTUDENT ANSWER:")
print(student_answer)

print("\nRETRIEVED CONTENT:")
print(result.get("retrieved_context"))

print("\nSEMANTIC SIMILARITY:")
print(result.get("semantic_similarity"))

print("\nLLM FEEDBACK:")
print(result.get("llm_feedback"))

print("\nSUGGESTED MARKS:")
print(result.get("suggested_marks"))

print("\n================================================")