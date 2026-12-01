
import json
from pathlib import Path

import pandas as pd

from src.word_recognition.iam_dataset import (
    load_iam_metadata,
    split_by_writer,
)
from src.word_recognition.word_data_generator import WordDataGenerator
from src.word_recognition.word_inference import (
    greedy_ctc_decode,
    load_word_model,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results" / "word_recognition"

PREDICTIONS_PATH = RESULTS_DIR / "test_predictions.csv"
SUMMARY_PATH = RESULTS_DIR / "test_evaluation_summary.json"

BATCH_SIZE = 4


def edit_distance(reference, prediction):
    """Calculate Levenshtein edit distance."""

    previous_row = list(range(len(prediction) + 1))

    for row_index, reference_char in enumerate(reference, start=1):
        current_row = [row_index]

        for column_index, prediction_char in enumerate(
            prediction, start=1
        ):
            insertion = current_row[column_index - 1] + 1
            deletion = previous_row[column_index] + 1
            substitution = (
                previous_row[column_index - 1]
                + (reference_char != prediction_char)
            )

            current_row.append(
                min(insertion, deletion, substitution)
            )

        previous_row = current_row

    return previous_row[-1]


def main():
    print("\n========== WORD MODEL TEST EVALUATION ==========")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load the dataset and reproduce the original split.
    print("\nLoading IAM dataset metadata...")

    dataframe = load_iam_metadata(verify_images=True)

    train_dataframe, validation_dataframe, test_dataframe = (
        split_by_writer(dataframe)
    )

    print(f"Training samples:   {len(train_dataframe):,}")
    print(f"Validation samples: {len(validation_dataframe):,}")
    print(f"Test samples:       {len(test_dataframe):,}")

    # 2. Load the best trained model and vocabulary.
    print("\nLoading best trained CRNN model...")

    model, vocabulary = load_word_model()

    print("Model loaded successfully.")
    print(f"Output classes: {vocabulary.num_classes}")

    # 3. Create a test generator without shuffling.
    test_generator = WordDataGenerator(
        dataframe=test_dataframe,
        vocabulary=vocabulary,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    print(f"Test batches: {len(test_generator):,}")

    # 4. Evaluate predictions.
    results = []

    total_character_errors = 0
    total_reference_characters = 0
    total_correct_words = 0
    total_words = 0

    total_batches = len(test_generator)

    print("\nRunning predictions on the test dataset...\n")

    for batch_number, batch in enumerate(test_generator, start=1):

        logits = model.predict(
            batch["images"],
            verbose=0,
        )

        predictions = greedy_ctc_decode(
            logits=logits,
            sequence_length=batch["input_lengths"],
            vocabulary=vocabulary,
        )

        actual_texts = batch["texts"]
        word_ids = batch["word_ids"]

        for word_id, actual, predicted in zip(
            word_ids,
            actual_texts,
            predictions,
        ):
            character_errors = edit_distance(
                actual,
                predicted,
            )

            total_character_errors += character_errors
            total_reference_characters += len(actual)

            is_correct = actual == predicted

            if is_correct:
                total_correct_words += 1

            total_words += 1

            results.append({
                "word_id": word_id,
                "actual_text": actual,
                "predicted_text": predicted,
                "character_errors": character_errors,
                "exact_match": is_correct,
            })

        if batch_number % 100 == 0 or batch_number == total_batches:
            print(
                f"Processed batches: "
                f"{batch_number:,}/{total_batches:,} | "
                f"Words evaluated: {total_words:,}"
            )

    # 5. Calculate final metrics.
    cer = (
        total_character_errors / total_reference_characters
        if total_reference_characters
        else 0.0
    )

    exact_word_accuracy = (
        total_correct_words / total_words
        if total_words
        else 0.0
    )

    # Each test image contains one reference word.
    # An incorrect or empty prediction counts as one word error.
    wer = 1.0 - exact_word_accuracy

    # 6. Save individual predictions.
    predictions_dataframe = pd.DataFrame(results)

    predictions_dataframe.to_csv(
        PREDICTIONS_PATH,
        index=False,
        encoding="utf-8",
    )

    # 7. Save evaluation summary.
    summary = {
        "model": "best_word_crnn.keras",
        "dataset": "IAM Handwriting Database",
        "evaluation_split": "Writer-independent test set",
        "test_samples": total_words,
        "correct_words": total_correct_words,
        "incorrect_words": total_words - total_correct_words,
        "character_errors": total_character_errors,
        "reference_characters": total_reference_characters,
        "character_error_rate": cer,
        "word_error_rate": wer,
        "exact_word_accuracy": exact_word_accuracy,
        "batch_size": BATCH_SIZE,
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    # 8. Display the final report.
    print("\n========== FINAL EVALUATION RESULTS ==========")

    print(f"Test samples:          {total_words:,}")
    print(f"Correct words:         {total_correct_words:,}")
    print(f"Incorrect words:       {total_words - total_correct_words:,}")

    print(
        f"Character Error Rate:  {cer * 100:.2f}%"
    )

    print(
        f"Word Error Rate:       {wer * 100:.2f}%"
    )

    print(
        f"Exact Word Accuracy:   {exact_word_accuracy * 100:.2f}%"
    )

    print("\n========== SAVED FILES ==========")
    print(f"Predictions: {PREDICTIONS_PATH}")
    print(f"Summary:     {SUMMARY_PATH}")

    print("\nWord model evaluation completed successfully!")


if __name__ == "__main__":
    main()
