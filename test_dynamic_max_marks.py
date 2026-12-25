from evaluation.revaluation import suggest_marks

test_cases = [
    (97, 5),
    (90, 10),
    (80, 15),
    (70, 2),
    (60, 20),
]

print("DYNAMIC MAXIMUM MARKS TEST")
print("-" * 45)

for accuracy, max_marks in test_cases:
    result = suggest_marks(accuracy, max_marks)

    print(
        f"Accuracy: {accuracy}% | "
        f"Maximum Marks: {max_marks} | "
        f"Suggested Marks: {result}"
    )