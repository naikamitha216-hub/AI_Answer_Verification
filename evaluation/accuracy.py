from difflib import SequenceMatcher

from .preprocessing import clean_text


def calculate_accuracy(key_text, student_text):
    """
    Calculate the percentage of matching words between
    the answer key and the student's answer.
    """

    # Step 1: Clean and split the answer key into words
    key_words = clean_text(key_text).split()

    # Step 2: Clean and split the student's answer into words
    student_words = clean_text(student_text).split()

    # Step 3: Handle an empty answer key
    if not key_words:
        return 0.0

    # Step 4: Compare the two sequences of words
    matcher = SequenceMatcher(
        None,
        key_words,
        student_words
    )

    # Step 5: Count the matching words
    matched = sum(
        i2 - i1
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
        if tag == "equal"
    )

    # Step 6: Calculate the matching percentage
    accuracy = (matched / len(key_words)) * 100

    # Step 7: Return the percentage rounded to 2 decimal places
    return round(accuracy, 2)