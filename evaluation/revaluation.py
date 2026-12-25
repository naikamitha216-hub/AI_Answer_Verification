def suggest_marks(accuracy, max_marks=5):
    """
    Prototype rule only; this is not a trained or validated grading model.
    Suggest marks based on word-matching percentage.
    """

    if max_marks <= 0:
        return 0

    if accuracy >= 90:
        fraction = 1.0
    elif accuracy >= 80:
        fraction = 0.9
    elif accuracy >= 70:
        fraction = 0.8
    elif accuracy >= 60:
        fraction = 0.7
    elif accuracy >= 50:
        fraction = 0.6
    else:
        fraction = 0.5

    suggested_marks = round(max_marks * fraction, 2)

    return max(0, min(max_marks, suggested_marks))


def decide_revaluation(teacher_marks, suggested_marks, threshold=1):
    """
    Compare teacher-awarded marks with suggested marks
    and recommend revaluation if the difference reaches the threshold.
    """

    # Step 1: Check whether both marks values are available
    if teacher_marks is None or suggested_marks is None:
        return None, "TEACHER MARKS NOT FOUND"

    # Step 2: Calculate the absolute difference
    difference = abs(
        float(teacher_marks) - float(suggested_marks)
    )

    # Step 3: Decide whether revaluation is recommended
    if difference >= threshold:
        decision = "REVALUATION RECOMMENDED"
    else:
        decision = "NO REVALUATION"

    # Step 4: Return the difference and decision
    return difference, decision