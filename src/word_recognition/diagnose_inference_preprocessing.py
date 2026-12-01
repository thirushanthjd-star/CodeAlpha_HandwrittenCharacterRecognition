
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.word_recognition.iam_dataset import (
    load_iam_metadata,
    split_by_writer,
)
from src.word_recognition.word_preprocessing import (
    pad_word_images,
    preprocess_word_image,
)
from src.word_recognition.word_inference import (
    load_word_model,
    preprocess_word_input,
    greedy_ctc_decode,
)
from src.word_recognition.word_inference import (
    calculate_output_lengths,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "word_recognition"
)

CSV_PATH = (
    RESULTS_DIR
    / "preprocessing_validation_comparison.csv"
)

JSON_PATH = (
    RESULTS_DIR
    / "preprocessing_validation_summary.json"
)

SAMPLE_SIZE = 256
BATCH_SIZE = 4
RANDOM_STATE = 42


def edit_distance(reference, prediction):
    previous_row = list(range(len(prediction) + 1))

    for row_index, reference_char in enumerate(
        reference, start=1
    ):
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


def calculate_metrics(actual_texts, predictions):
    total_errors = 0
    total_characters = 0
    correct_words = 0

    for actual, predicted in zip(
        actual_texts, predictions
    ):
        total_errors += edit_distance(actual, predicted)
        total_characters += len(actual)

        if actual == predicted:
            correct_words += 1

    total_words = len(actual_texts)

    return {
        "samples": total_words,
        "correct_words": correct_words,
        "incorrect_words": total_words - correct_words,
        "character_error_rate": (
            total_errors / total_characters
            if total_characters
            else 0.0
        ),
        "exact_word_accuracy": (
            correct_words / total_words
            if total_words
            else 0.0
        ),
    }


def main():
    print("\n========== PREPROCESSING COMPARISON ==========")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Recreate the original writer-independent split.
    print("\nLoading IAM metadata...")

    dataframe = load_iam_metadata(verify_images=True)

    _, validation_dataframe, _ = split_by_writer(dataframe)

    print(
        f"Validation samples available: "
        f"{len(validation_dataframe):,}"
    )

    # 2. Select a deterministic validation subset.
    sample_count = min(
        SAMPLE_SIZE,
        len(validation_dataframe),
    )

    sample_dataframe = (
        validation_dataframe
        .sample(
            n=sample_count,
            random_state=RANDOM_STATE,
        )
        .reset_index(drop=True)
    )

    print(f"Diagnostic samples: {sample_count}")

    # 3. Load the existing best model.
    print("\nLoading trained CRNN model...")

    model, vocabulary = load_word_model()

    print("Model loaded successfully.")

    results = []

    actual_texts = []
    predictions_training = []
    predictions_inference = []

    total_batches = (
        (sample_count + BATCH_SIZE - 1) // BATCH_SIZE
    )

    # 4. Process identical samples with both methods.
    for batch_number, start in enumerate(
        range(0, sample_count, BATCH_SIZE),
        start=1,
    ):
        batch_dataframe = sample_dataframe.iloc[
            start:start + BATCH_SIZE
        ]

        training_images = []
        inference_images = []
        batch_texts = []
        batch_ids = []

        for row in batch_dataframe.itertuples(index=False):

            # Method A: original training preprocessing.
            training_image = preprocess_word_image(
                row.image_path
            )

            # Method B: current live-inference preprocessing.
            with Image.open(row.image_path) as source:
                original_image = source.copy()

            inference_image = preprocess_word_input(
                original_image
            )

            training_images.append(training_image)
            inference_images.append(inference_image)

            batch_texts.append(str(row.transcription))
            batch_ids.append(row.word_id)

        # Pad both batches independently.
        training_batch, training_widths = pad_word_images(
            training_images,
            width_multiple=4,
        )

        inference_batch, inference_widths = pad_word_images(
            inference_images,
            width_multiple=4,
        )

        # 5. Predict using the same model.
        training_logits = model.predict(
            training_batch,
            verbose=0,
        )

        inference_logits = model.predict(
            inference_batch,
            verbose=0,
        )

        # 6. Decode both predictions.
        training_lengths = calculate_output_lengths(
            training_widths
        )

        inference_lengths = calculate_output_lengths(
            inference_widths
        )

        training_predictions = greedy_ctc_decode(
            training_logits,
            training_lengths,
            vocabulary,
        )

        inference_predictions = greedy_ctc_decode(
            inference_logits,
            inference_lengths,
            vocabulary,
        )

        actual_texts.extend(batch_texts)
        predictions_training.extend(training_predictions)
        predictions_inference.extend(inference_predictions)

        # 7. Store individual comparisons.
        for index, (word_id, actual) in enumerate(
            zip(batch_ids, batch_texts)
        ):
            training_prediction = training_predictions[index]
            inference_prediction = inference_predictions[index]

            results.append({
                "word_id": word_id,
                "actual_text": actual,
                "training_preprocessing_prediction": (
                    training_prediction
                ),
                "inference_preprocessing_prediction": (
                    inference_prediction
                ),
                "training_exact_match": (
                    actual == training_prediction
                ),
                "inference_exact_match": (
                    actual == inference_prediction
                ),
                "predictions_differ": (
                    training_prediction != inference_prediction
                ),
                "training_width": int(
                    training_images[index].shape[1]
                ),
                "inference_width": int(
                    inference_images[index].shape[1]
                ),
            })

        print(
            f"Processed batches: "
            f"{batch_number}/{total_batches} | "
            f"Words: {len(actual_texts)}/{sample_count}"
        )

    # 8. Calculate metrics.
    training_metrics = calculate_metrics(
        actual_texts,
        predictions_training,
    )

    inference_metrics = calculate_metrics(
        actual_texts,
        predictions_inference,
    )

    different_predictions = sum(
        row["predictions_differ"]
        for row in results
    )

    # 9. Save diagnostic outputs separately.
    comparison_dataframe = pd.DataFrame(results)

    comparison_dataframe.to_csv(
        CSV_PATH,
        index=False,
        encoding="utf-8",
    )

    summary = {
        "dataset": "IAM Handwriting Database",
        "evaluation_split": "Writer-independent validation subset",
        "sample_size": sample_count,
        "random_state": RANDOM_STATE,
        "training_preprocessing": training_metrics,
        "current_inference_preprocessing": inference_metrics,
        "different_predictions": different_predictions,
        "identical_prediction_count": (
            sample_count - different_predictions
        ),
    }

    with open(JSON_PATH, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    # 10. Display results.
    print("\n========== COMPARISON RESULTS ==========")

    print("\nMethod A: Training preprocessing")
    print(
        f"Exact word accuracy: "
        f"{training_metrics['exact_word_accuracy'] * 100:.2f}%"
    )
    print(
        f"CER: "
        f"{training_metrics['character_error_rate'] * 100:.2f}%"
    )

    print("\nMethod B: Current inference preprocessing")
    print(
        f"Exact word accuracy: "
        f"{inference_metrics['exact_word_accuracy'] * 100:.2f}%"
    )
    print(
        f"CER: "
        f"{inference_metrics['character_error_rate'] * 100:.2f}%"
    )

    print(
        f"\nDifferent predictions: "
        f"{different_predictions}/{sample_count}"
    )

    print("\nSaved diagnostic files:")
    print(CSV_PATH)
    print(JSON_PATH)

    print("\nPreprocessing comparison completed.")


if __name__ == "__main__":
    main()
