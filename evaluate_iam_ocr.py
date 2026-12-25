
import pandas as pd
import re

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "datasets"
    / "prepared"
    / "experiments"
    / "iam_ocr_predictions.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "datasets"
    / "prepared"
    / "experiments"
    / "iam_ocr_performance.csv"
)


def normalize_text(text):

    text = str(text).lower()

    text = re.sub(r"[^a-z0-9\s]", "", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def edit_distance(reference, predicted):

    rows = len(reference) + 1
    cols = len(predicted) + 1

    dp = [
        [0] * cols
        for _ in range(rows)
    ]

    for i in range(rows):
        dp[i][0] = i

    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):

        for j in range(1, cols):

            cost = (
                0
                if reference[i - 1] == predicted[j - 1]
                else 1
            )

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    return dp[-1][-1]


def main():

    df = pd.read_csv(INPUT_FILE)

    # Keep reliable reference transcriptions
    df = df[
        (df["Transcription_Status"] == "ok")
        & (df["OCR_Status"] == "Success")
    ].copy()

    character_errors = 0
    total_characters = 0

    word_errors = 0
    total_words = 0

    cer_values = []
    wer_values = []

    for _, row in df.iterrows():

        actual = normalize_text(row["Actual_Text"])
        predicted = normalize_text(row["OCR_Text"])

        # Character error rate
        char_distance = edit_distance(
            actual,
            predicted
        )

        cer = (
            char_distance / len(actual)
            if len(actual) > 0
            else 0
        )

        # Word error rate
        actual_words = actual.split()
        predicted_words = predicted.split()

        word_distance = edit_distance(
            actual_words,
            predicted_words
        )

        wer = (
            word_distance / len(actual_words)
            if len(actual_words) > 0
            else 0
        )

        character_errors += char_distance
        total_characters += len(actual)

        word_errors += word_distance
        total_words += len(actual_words)

        cer_values.append(cer)
        wer_values.append(wer)

    overall_cer = (
        character_errors / total_characters
        if total_characters else 0
    )

    overall_wer = (
        word_errors / total_words
        if total_words else 0
    )

    print("\n========== IAM OCR PERFORMANCE ==========")

    print("Reliable reference images:", len(df))

    print("Total reference characters:", total_characters)

    print("Total reference words:", total_words)

    print("Character errors:", character_errors)

    print("Word errors:", word_errors)

    print("\nCharacter Error Rate (CER):",
          round(overall_cer, 4))

    print("CER percentage:",
          round(overall_cer * 100, 2), "%")

    print("\nWord Error Rate (WER):",
          round(overall_wer, 4))

    print("WER percentage:",
          round(overall_wer * 100, 2), "%")

    print("\nAverage image-level CER:",
          round(sum(cer_values) / len(cer_values), 4))

    print("Average image-level WER:",
          round(sum(wer_values) / len(wer_values), 4))

    print(
        "\nEmpty OCR predictions:",
        (df["OCR_Text"].fillna("").str.strip() == "").sum()
    )

    # Save performance results
    df["CER"] = cer_values
    df["WER"] = wer_values

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nPerformance file saved:")
    print(OUTPUT_FILE)

    print("\nIAM OCR PERFORMANCE EVALUATION COMPLETED!")


if __name__ == "__main__":
    main()
