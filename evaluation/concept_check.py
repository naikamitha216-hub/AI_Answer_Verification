def check_required_concepts(student_answer, required_concepts):
    """
    Check which required concepts appear in the student answer.
    """
    answer = student_answer.lower()

    found = []
    missing = []

    for concept in required_concepts:
        if concept.lower() in answer:
            found.append(concept)
        else:
            missing.append(concept)

    total = len(required_concepts)

    coverage = (
        len(found) / total * 100
        if total > 0
        else 0
    )

    return {
        "found_concepts": found,
        "missing_concepts": missing,
        "coverage_percentage": round(coverage, 2)
    }