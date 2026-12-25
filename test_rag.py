from evaluation.rag_evaluation import evaluate_with_rag


answer_key = """
A computer network is a collection of interconnected devices
that communicate and share resources.

OSI model consists of seven layers:
Physical, Data Link, Network, Transport, Session,
Presentation and Application.

TCP is a connection-oriented protocol.
UDP is a connectionless protocol.
"""


question = "Explain the seven layers of the OSI model."

student_answer = """
The OSI model is a networking reference model
consisting of seven layers: Physical, Data Link,
Network, Transport, Session, Presentation
and Application.
"""


result = evaluate_with_rag(
    answer_key,
    student_answer,
    max_marks=5,
    question_text=question
)

print("\n========== RAG RESULT ==========\n")

if "error" in result:
    print(result["error"])
else:
    print("Similarity:", result["semantic_similarity"])

    print("\nRetrieved Content:")
    print(result["retrieved_context"])

    print("\nLLM Evaluation:")
    print(result["llm_feedback"])

print("\n========== TEST COMPLETED ==========")