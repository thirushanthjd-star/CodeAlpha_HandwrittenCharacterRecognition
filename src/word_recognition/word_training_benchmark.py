
import time
import numpy as np
import tensorflow as tf

from src.word_recognition.iam_dataset import (
    load_iam_metadata,
    split_by_writer,
)
from src.word_recognition.word_vocabulary import WordVocabulary
from src.word_recognition.word_data_generator import WordDataGenerator
from src.word_recognition.crnn_model import build_crnn_model
from src.word_recognition.word_training import (
    BATCH_SIZE,
    LEARNING_RATE,
    GRADIENT_CLIP_NORM,
    train_step,
    convert_batch_to_tensors,
)


# Benchmark configuration
WARMUP_BATCHES = 4
MEASURED_BATCHES = 20


def get_memory_usage_mb():
    """Return current process memory usage, if psutil is available."""
    try:
        import psutil

        process = psutil.Process()
        return process.memory_info().rss / (1024 * 1024)

    except ImportError:
        return None


def run_training_benchmark(
    train_dataframe,
    vocabulary,
    warmup_batches=WARMUP_BATCHES,
    measured_batches=MEASURED_BATCHES,
):
    if warmup_batches < 1 or measured_batches < 1:
        raise ValueError(
            "At least one warm-up and measured batch are required."
        )

    generator = WordDataGenerator(
        dataframe=train_dataframe,
        vocabulary=vocabulary,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    if len(generator) <= warmup_batches:
        raise ValueError("Not enough batches for benchmarking.")

    model = build_crnn_model(
        num_classes=vocabulary.num_classes,
        lstm_units=128,
    )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE,
        clipnorm=GRADIENT_CLIP_NORM,
    )

    print("\n========== BENCHMARK CONFIGURATION ==========")
    print(f"Training samples: {len(train_dataframe):,}")
    print(f"Total batches per epoch: {len(generator):,}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Warm-up batches: {warmup_batches}")
    print(f"Measured batches: {measured_batches}")
    print(f"Model parameters: {model.count_params():,}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Gradient clipping: {GRADIENT_CLIP_NORM}")

    batch_iterator = iter(generator)

    print("\n========== WARM-UP ==========")

    for index in range(warmup_batches):
        batch = next(batch_iterator)
        tensors = convert_batch_to_tensors(batch)

        loss = train_step(
            model,
            optimizer,
            *tensors,
        )

        print(
            f"Warm-up batch {index + 1}: "
            f"loss = {float(loss.numpy()):.6f}"
        )

    print("\n========== MEASURED TRAINING ==========")

    batch_times = []
    batch_widths = []
    measured_losses = []
    total_images = 0

    memory_before = get_memory_usage_mb()

    for index in range(measured_batches):

        # Include data loading and preprocessing in the measurement.
        start_time = time.perf_counter()

        batch = next(batch_iterator)
        tensors = convert_batch_to_tensors(batch)

        loss = train_step(
            model,
            optimizer,
            *tensors,
        )

        # Synchronize TensorFlow before stopping the timer.
        loss_value = float(loss.numpy())

        elapsed = time.perf_counter() - start_time

        batch_times.append(elapsed)
        batch_widths.append(batch["images"].shape[2])
        measured_losses.append(loss_value)
        total_images += len(batch["texts"])

        print(
            f"Measured batch {index + 1:02d}: "
            f"{elapsed:.3f} sec | "
            f"width = {batch['images'].shape[2]} | "
            f"loss = {loss_value:.6f}"
        )

    memory_after = get_memory_usage_mb()

    batch_times = np.asarray(batch_times, dtype=np.float64)

    total_time = float(np.sum(batch_times))
    average_batch_time = float(np.mean(batch_times))
    median_batch_time = float(np.median(batch_times))

    average_image_time = total_time / total_images
    images_per_second = total_images / total_time

    # Use the median to reduce the influence of occasional slow batches.
    median_epoch_seconds = median_batch_time * len(generator)

    # Also report the mean-based estimate for comparison.
    mean_epoch_seconds = average_batch_time * len(generator)

    print("\n========== TRAINING SPEED REPORT ==========")
    print(f"Measured batches: {len(batch_times)}")
    print(f"Measured images: {total_images}")
    print(f"Total measured time: {total_time:.2f} seconds")
    print(f"Average batch time: {average_batch_time:.3f} seconds")
    print(f"Median batch time: {median_batch_time:.3f} seconds")
    print(f"Average image time: {average_image_time:.4f} seconds")
    print(f"Throughput: {images_per_second:.2f} images/second")

    print("\n========== FULL EPOCH ESTIMATES ==========")

    print(
        f"Median-based estimate: "
        f"{median_epoch_seconds / 60:.2f} minutes"
    )

    print(
        f"Mean-based estimate: "
        f"{mean_epoch_seconds / 60:.2f} minutes"
    )

    print(
        f"Median-based estimate: "
        f"{median_epoch_seconds / 3600:.2f} hours"
    )

    print(
        f"Mean-based estimate: "
        f"{mean_epoch_seconds / 3600:.2f} hours"
    )

    print("\n========== BATCH WIDTH REPORT ==========")
    print(f"Minimum padded width: {min(batch_widths)}")
    print(f"Maximum padded width: {max(batch_widths)}")
    print(f"Average padded width: {np.mean(batch_widths):.2f}")

    print("\n========== MEMORY REPORT ==========")

    if memory_before is not None and memory_after is not None:
        print(f"Memory before: {memory_before:.2f} MB")
        print(f"Memory after: {memory_after:.2f} MB")
        print(
            f"Memory difference: "
            f"{memory_after - memory_before:+.2f} MB"
        )
    else:
        print("Memory measurement unavailable.")
        print("Install psutil if memory tracking is required.")

    print("\n========== BENCHMARK VALIDATION ==========")

    assert np.all(np.isfinite(measured_losses))
    assert np.all(batch_times > 0)
    assert images_per_second > 0

    print("Training steps: PASS")
    print("Finite losses: PASS")
    print("Timing measurements: PASS")
    print("Batch width measurements: PASS")

    print("\nTraining benchmark completed successfully!")


if __name__ == "__main__":

    print("Loading verified IAM dataset...")

    dataframe = load_iam_metadata(
        verify_images=True,
    )

    train_dataframe, validation_dataframe, test_dataframe = (
        split_by_writer(dataframe)
    )

    vocabulary = WordVocabulary.load()

    run_training_benchmark(
        train_dataframe=train_dataframe,
        vocabulary=vocabulary,
        warmup_batches=WARMUP_BATCHES,
        measured_batches=MEASURED_BATCHES,
    )
