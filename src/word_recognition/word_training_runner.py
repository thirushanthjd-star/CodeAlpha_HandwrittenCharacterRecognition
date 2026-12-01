
import csv
import json
import time
from pathlib import Path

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
    validation_step,
    convert_batch_to_tensors,
)


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

MAX_EPOCHS = 30

EARLY_STOPPING_PATIENCE = 8

LR_REDUCTION_PATIENCE = 3
LR_REDUCTION_FACTOR = 0.5
MIN_LEARNING_RATE = 0.000001

LSTM_UNITS = 128

RANDOM_SEED = 42

RESUME_IF_CHECKPOINT_EXISTS = True

PROGRESS_PRINT_INTERVAL = 500


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

WORD_MODEL_DIR = PROJECT_ROOT / "models" / "word_recognition"

CHECKPOINT_DIR = WORD_MODEL_DIR / "checkpoints"

LATEST_CHECKPOINT_DIR = CHECKPOINT_DIR / "latest"

BEST_CHECKPOINT_DIR = CHECKPOINT_DIR / "best"

BEST_MODEL_PATH = WORD_MODEL_DIR / "best_word_crnn.keras"

LAST_MODEL_PATH = WORD_MODEL_DIR / "last_word_crnn.keras"

HISTORY_PATH = WORD_MODEL_DIR / "training_history.csv"

CONFIG_PATH = WORD_MODEL_DIR / "training_config.json"


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_random_seeds():
    """Set random seeds for reproducible initialization."""

    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)


# ============================================================
# DIRECTORY SETUP
# ============================================================

def create_training_directories():
    """Create directories required for training."""

    WORD_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    BEST_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# TRAINING CONFIGURATION FILE
# ============================================================

def save_training_config(train_count, validation_count, vocabulary):
    """Save the configuration used for this training run."""

    config = {
        "architecture": "CRNN_BiLSTM_CTC",
        "dataset": "IAM Handwriting Database 3.0",
        "training_samples": int(train_count),
        "validation_samples": int(validation_count),
        "batch_size": BATCH_SIZE,
        "maximum_epochs": MAX_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
        "lstm_units": LSTM_UNITS,
        "number_of_characters": len(vocabulary.characters),
        "number_of_output_classes": vocabulary.num_classes,
        "ctc_blank_index": vocabulary.BLANK_INDEX,
        "random_seed": RANDOM_SEED,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "lr_reduction_patience": LR_REDUCTION_PATIENCE,
        "lr_reduction_factor": LR_REDUCTION_FACTOR,
        "minimum_learning_rate": MIN_LEARNING_RATE,
    }

    with open(CONFIG_PATH, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)

    print(f"Training configuration saved: {CONFIG_PATH}")


# ============================================================
# HISTORY MANAGEMENT
# ============================================================

HISTORY_FIELDS = [
    "epoch",
    "training_loss",
    "validation_loss",
    "learning_rate",
    "epoch_seconds",
    "training_samples",
    "validation_samples",
    "best_validation_loss",
]


def append_training_history(record):
    """Append one completed epoch to the CSV history."""

    file_exists = HISTORY_PATH.exists()

    with open(
        HISTORY_PATH,
        "a",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=HISTORY_FIELDS,
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(record)


# ============================================================
# GENERATOR CREATION
# ============================================================

def create_generators(
    train_dataframe,
    validation_dataframe,
    vocabulary,
):
    """Create training and validation data generators."""

    train_generator = WordDataGenerator(
        dataframe=train_dataframe,
        vocabulary=vocabulary,
        batch_size=BATCH_SIZE,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    validation_generator = WordDataGenerator(
        dataframe=validation_dataframe,
        vocabulary=vocabulary,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    return train_generator, validation_generator


# ============================================================
# TRAINING EPOCH
# ============================================================

def train_one_epoch(
    model,
    optimizer,
    generator,
    epoch_number,
):
    """Train the model over the complete training dataset."""

    total_loss = 0.0
    total_samples = 0

    total_batches = len(generator)

    start_time = time.perf_counter()

    print(f"\nStarting training epoch {epoch_number}...")

    for batch_number, batch in enumerate(generator, start=1):

        tensors = convert_batch_to_tensors(batch)

        loss = train_step(
            model,
            optimizer,
            *tensors,
        )

        loss_value = float(loss.numpy())

        if not np.isfinite(loss_value):
            raise RuntimeError(
                f"Non-finite training loss at epoch {epoch_number}, "
                f"batch {batch_number}."
            )

        current_batch_size = len(batch["texts"])

        total_loss += loss_value * current_batch_size
        total_samples += current_batch_size

        if (
            batch_number % PROGRESS_PRINT_INTERVAL == 0
            or batch_number == total_batches
        ):
            average_loss = total_loss / total_samples

            elapsed = time.perf_counter() - start_time

            print(
                f"Epoch {epoch_number} | "
                f"Batch {batch_number:,}/{total_batches:,} | "
                f"Loss: {average_loss:.5f} | "
                f"Elapsed: {elapsed / 60:.1f} min"
            )

    if total_samples == 0:
        raise RuntimeError("Training generator produced no samples.")

    epoch_seconds = time.perf_counter() - start_time

    average_training_loss = total_loss / total_samples

    return average_training_loss, epoch_seconds


# ============================================================
# VALIDATION EPOCH
# ============================================================

def validate_one_epoch(
    model,
    generator,
    epoch_number,
):
    """Evaluate validation loss without updating model weights."""

    total_loss = 0.0
    total_samples = 0

    total_batches = len(generator)

    start_time = time.perf_counter()

    print(f"\nStarting validation epoch {epoch_number}...")

    for batch_number, batch in enumerate(generator, start=1):

        tensors = convert_batch_to_tensors(batch)

        loss = validation_step(
            model,
            *tensors,
        )

        loss_value = float(loss.numpy())

        if not np.isfinite(loss_value):
            raise RuntimeError(
                f"Non-finite validation loss at epoch {epoch_number}, "
                f"batch {batch_number}."
            )

        current_batch_size = len(batch["texts"])

        total_loss += loss_value * current_batch_size
        total_samples += current_batch_size

        if (
            batch_number % PROGRESS_PRINT_INTERVAL == 0
            or batch_number == total_batches
        ):
            average_loss = total_loss / total_samples

            elapsed = time.perf_counter() - start_time

            print(
                f"Validation | "
                f"Batch {batch_number:,}/{total_batches:,} | "
                f"Loss: {average_loss:.5f} | "
                f"Elapsed: {elapsed / 60:.1f} min"
            )

    if total_samples == 0:
        raise RuntimeError("Validation generator produced no samples.")

    return total_loss / total_samples


# ============================================================
# CHECKPOINT SETUP
# ============================================================

def create_checkpoint_system(model, optimizer):

    epoch_variable = tf.Variable(
        0,
        dtype=tf.int64,
        trainable=False,
        name="completed_epochs",
    )

    best_validation_loss = tf.Variable(
        float("inf"),
        dtype=tf.float32,
        trainable=False,
        name="best_validation_loss",
    )

    epochs_without_improvement = tf.Variable(
        0,
        dtype=tf.int64,
        trainable=False,
        name="epochs_without_improvement",
    )

    lr_bad_epochs = tf.Variable(
        0,
        dtype=tf.int64,
        trainable=False,
        name="lr_bad_epochs",
    )

    checkpoint = tf.train.Checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=epoch_variable,
        best_validation_loss=best_validation_loss,
        epochs_without_improvement=epochs_without_improvement,
        lr_bad_epochs=lr_bad_epochs,
    )

    latest_manager = tf.train.CheckpointManager(
        checkpoint,
        str(LATEST_CHECKPOINT_DIR),
        max_to_keep=3,
    )

    best_manager = tf.train.CheckpointManager(
        checkpoint,
        str(BEST_CHECKPOINT_DIR),
        max_to_keep=1,
    )

    return (
        checkpoint,
        latest_manager,
        best_manager,
        epoch_variable,
        best_validation_loss,
        epochs_without_improvement,
        lr_bad_epochs,
    )


# ============================================================
# CHECKPOINT RESTORE
# ============================================================

def restore_training_state(
    checkpoint,
    latest_manager,
    epoch_variable,
):
    """Restore the latest completed training epoch if available."""

    latest_path = latest_manager.latest_checkpoint

    if not RESUME_IF_CHECKPOINT_EXISTS or latest_path is None:
        print("\nNo previous training checkpoint found.")
        print("Starting a new training run.")
        return False

    print("\n========== RESTORING TRAINING ==========")
    print(f"Checkpoint: {latest_path}")

    status = checkpoint.restore(latest_path)

    status.assert_existing_objects_matched()

    print(
        f"Successfully restored completed epoch "
        f"{int(epoch_variable.numpy())}."
    )

    return True


# ============================================================
# LEARNING RATE REDUCTION
# ============================================================

def update_learning_rate(
    optimizer,
    validation_improved,
    lr_bad_epochs,
):
    """Reduce learning rate after repeated validation stagnation."""

    if validation_improved:
        lr_bad_epochs.assign(0)
        return False

    lr_bad_epochs.assign_add(1)

    if int(lr_bad_epochs.numpy()) < LR_REDUCTION_PATIENCE:
        return False

    current_lr = float(
        tf.keras.backend.get_value(optimizer.learning_rate)
    )

    new_lr = max(
        current_lr * LR_REDUCTION_FACTOR,
        MIN_LEARNING_RATE,
    )

    if new_lr >= current_lr:
        return False

    optimizer.learning_rate.assign(new_lr)

    lr_bad_epochs.assign(0)

    print(
        f"\nLearning rate reduced: "
        f"{current_lr:.8f} -> {new_lr:.8f}"
    )

    return True


# ============================================================
# MAIN TRAINING FUNCTION
# ============================================================

def run_full_training(
    train_dataframe,
    validation_dataframe,
    vocabulary,
):

    create_training_directories()
    set_random_seeds()

    save_training_config(
        len(train_dataframe),
        len(validation_dataframe),
        vocabulary,
    )

    train_generator, validation_generator = create_generators(
        train_dataframe,
        validation_dataframe,
        vocabulary,
    )

    print("\n========== TRAINING DATA ==========")
    print(f"Training samples: {len(train_dataframe):,}")
    print(f"Training batches: {len(train_generator):,}")
    print(f"Validation samples: {len(validation_dataframe):,}")
    print(f"Validation batches: {len(validation_generator):,}")
    print(f"Batch size: {BATCH_SIZE}")

    model = build_crnn_model(
        num_classes=vocabulary.num_classes,
        lstm_units=LSTM_UNITS,
    )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE,
        clipnorm=GRADIENT_CLIP_NORM,
    )

    # Build model variables before checkpoint restoration.
    model(
        tf.zeros(
            (1, 64, 64, 1),
            dtype=tf.float32,
        ),
        training=False,
    )

    # Build optimizer variables before restoring its state.
    optimizer.build(model.trainable_variables)

    print(f"\nModel parameters: {model.count_params():,}")
    print(f"Optimizer: Adam")
    print(f"Initial learning rate: {LEARNING_RATE}")
    print(f"Maximum epochs: {MAX_EPOCHS}")

    (
        checkpoint,
        latest_manager,
        best_manager,
        epoch_variable,
        best_validation_loss,
        epochs_without_improvement,
        lr_bad_epochs,
    ) = create_checkpoint_system(model, optimizer)

    restored = restore_training_state(
        checkpoint,
        latest_manager,
        epoch_variable,
    )

    if not restored:
        epoch_variable.assign(0)
        best_validation_loss.assign(float("inf"))
        epochs_without_improvement.assign(0)
        lr_bad_epochs.assign(0)

    starting_epoch = int(epoch_variable.numpy()) + 1

    if starting_epoch > MAX_EPOCHS:
        print("\nThe configured maximum epoch count is already complete.")
        return model

    print("\n========== FULL TRAINING ==========")

    try:

        for epoch_number in range(starting_epoch, MAX_EPOCHS + 1):

            epoch_start = time.perf_counter()

            print("\n" + "=" * 60)
            print(f"EPOCH {epoch_number}/{MAX_EPOCHS}")
            print("=" * 60)

            # ---------------- TRAINING ----------------

            training_loss, training_seconds = train_one_epoch(
                model,
                optimizer,
                train_generator,
                epoch_number,
            )

            # ---------------- VALIDATION ----------------

            validation_loss = validate_one_epoch(
                model,
                validation_generator,
                epoch_number,
            )

            epoch_seconds = time.perf_counter() - epoch_start

            current_best = float(best_validation_loss.numpy())

            validation_improved = (
                validation_loss < current_best
            )

            if validation_improved:

                best_validation_loss.assign(validation_loss)
                epochs_without_improvement.assign(0)

                print("\nNew best validation loss!")

                # Save the complete best model.
                model.save(BEST_MODEL_PATH)

                # Save a matching TensorFlow checkpoint.
                best_manager.save(
                    checkpoint_number=epoch_number
                )

                print(f"Best model saved: {BEST_MODEL_PATH}")

            else:
                epochs_without_improvement.assign_add(1)

            # ---------------- LEARNING RATE ----------------

            update_learning_rate(
                optimizer,
                validation_improved,
                lr_bad_epochs,
            )

            current_lr = float(
                tf.keras.backend.get_value(optimizer.learning_rate)
            )

            # ---------------- SAVE CHECKPOINT ----------------

            epoch_variable.assign(epoch_number)

            latest_path = latest_manager.save(
                checkpoint_number=epoch_number
            )

            # ---------------- SAVE HISTORY ----------------

            record = {
                "epoch": epoch_number,
                "training_loss": f"{training_loss:.8f}",
                "validation_loss": f"{validation_loss:.8f}",
                "learning_rate": f"{current_lr:.10f}",
                "epoch_seconds": f"{epoch_seconds:.2f}",
                "training_samples": len(train_dataframe),
                "validation_samples": len(validation_dataframe),
                "best_validation_loss": (
                    f"{float(best_validation_loss.numpy()):.8f}"
                ),
            }

            append_training_history(record)

            # ---------------- EPOCH SUMMARY ----------------

            print("\n========== EPOCH SUMMARY ==========")
            print(f"Epoch: {epoch_number}/{MAX_EPOCHS}")
            print(f"Training loss: {training_loss:.6f}")
            print(f"Validation loss: {validation_loss:.6f}")
            print(
                f"Best validation loss: "
                f"{float(best_validation_loss.numpy()):.6f}"
            )
            print(f"Learning rate: {current_lr:.8f}")
            print(f"Training time: {training_seconds / 60:.2f} minutes")
            print(f"Total epoch time: {epoch_seconds / 60:.2f} minutes")
            print(f"Latest checkpoint: {latest_path}")

            # ---------------- EARLY STOPPING ----------------

            if (
                int(epochs_without_improvement.numpy())
                >= EARLY_STOPPING_PATIENCE
            ):
                print("\nEarly stopping triggered.")
                print(
                    "Validation loss did not improve for "
                    f"{EARLY_STOPPING_PATIENCE} consecutive epochs."
                )
                break

    except KeyboardInterrupt:

        print("\n\nTraining interrupted by the user.")

        print(
            "The latest completed epoch is saved in the checkpoint "
            "directory."
        )

        print(
            "Run this script again to resume from that completed epoch."
        )

        return model

    # ========================================================
    # FINAL SAVE
    # ========================================================

    model.save(LAST_MODEL_PATH)

    print("\n========== TRAINING FINISHED ==========")
    print(f"Completed epochs: {int(epoch_variable.numpy())}")
    print(
        f"Best validation loss: "
        f"{float(best_validation_loss.numpy()):.6f}"
    )
    print(f"Best model: {BEST_MODEL_PATH}")
    print(f"Last model: {LAST_MODEL_PATH}")
    print(f"Training history: {HISTORY_PATH}")

    return model


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    print("Loading and verifying IAM dataset...")

    dataframe = load_iam_metadata(
        verify_images=True,
    )

    train_dataframe, validation_dataframe, test_dataframe = (
        split_by_writer(dataframe)
    )

    vocabulary = WordVocabulary.load()

    print("\n========== DATASET READY ==========")
    print(f"Training: {len(train_dataframe):,}")
    print(f"Validation: {len(validation_dataframe):,}")
    print(f"Testing: {len(test_dataframe):,}")
    print(f"Vocabulary characters: {len(vocabulary.characters)}")
    print(f"Output classes: {vocabulary.num_classes}")

    run_full_training(
        train_dataframe=train_dataframe,
        validation_dataframe=validation_dataframe,
        vocabulary=vocabulary,
    )
