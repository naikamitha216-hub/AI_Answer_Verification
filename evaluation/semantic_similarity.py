from sentence_transformers import SentenceTransformer, util

# Load the pre-trained semantic similarity model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def calculate_semantic_similarity(answer_key, student_answer):
    """
    Compare the meaning of the answer key and student answer.
    Returns a cosine similarity score between -1 and 1.
    """

    if not answer_key.strip() or not student_answer.strip():
        return 0.0

    embeddings = model.encode(
        [answer_key, student_answer],
        convert_to_tensor=True
    )

    similarity = util.cos_sim(
        embeddings[0], embeddings[1]
    ).item()

    return round(similarity, 4)


if __name__ == "__main__":
    answer_key = (
        "Encapsulation combines data and methods into a single unit."
    )

    student_answer = (
        "Encapsulation means wrapping variables and methods inside a class."
    )

    score = calculate_semantic_similarity(
        answer_key, student_answer
    )

    print("Answer Key:", answer_key)
    print("Student Answer:", student_answer)
    print("Semantic Similarity Score:", score)