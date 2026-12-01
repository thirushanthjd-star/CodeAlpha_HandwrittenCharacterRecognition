
import numpy as np
import tensorflow as tf

from src.word_recognition.ctc_loss import compute_ctc_loss
from src.word_recognition.crnn_model import build_crnn_model
from src.word_recognition.iam_dataset import (
    load_iam_metadata,
    split_by_writer,
)
from src.word_recognition.word_data_generator import WordDataGenerator
from src.word_recognition.word_vocabulary import WordVocabulary


BATCH_SIZE = 4
LEARNING_RATE = 0.0001
GRADIENT_CLIP_NORM = 5.0


@tf.function(reduce_retracing=True)
def train_step(model, optimizer, images, labels, input_lengths, label_lengths):
    """Perform one CRNN training step using CTC loss."""

    with tf.GradientTape() as tape:
        logits = model(images, training=True)

        losses = compute_ctc_loss(
            labels=labels,
            logits=logits,
            input_lengths=input_lengths,
            label_lengths=label_lengths,
            blank_index=0,
        )

        mean_loss = tf.reduce_mean(losses)

    gradients = tape.gradient(
        mean_loss,
        model.trainable_variables,
    )

    gradient_variable_pairs = [
        (gradient, variable)
        for gradient, variable in zip(
            gradients,
            model.trainable_variables,
        )
        if gradient is not None
    ]

    if not gradient_variable_pairs:
        raise RuntimeError("No gradients were calculated.")

    valid_gradients, valid_variables = zip(*gradient_variable_pairs)

    for gradient in valid_gradients:
        tf.debugging.assert_all_finite(
            gradient,
            "Training gradient contains NaN or infinity.",
        )

    optimizer.apply_gradients(
        zip(valid_gradients, valid_variables)
    )

    return mean_loss


@tf.function(reduce_retracing=True)
def validation_step(model, images, labels, input_lengths, label_lengths):
    """Calculate validation loss without updating model weights."""

    logits = model(images, training=False)

    losses = compute_ctc_loss(
        labels=labels,
        logits=logits,
        input_lengths=input_lengths,
        label_lengths=label_lengths,
        blank_index=0,
    )

    mean_loss = tf.reduce_mean(losses)

    tf.debugging.assert_all_finite(
        mean_loss,
        "Validation loss contains NaN or infinity.",
    )

    return mean_loss


def convert_batch_to_tensors(batch):
    """Convert a generated batch into TensorFlow tensors."""

    return (
        tf.convert_to_tensor(batch["images"], dtype=tf.float32),
        tf.convert_to_tensor(batch["labels"], dtype=tf.int32),
        tf.convert_to_tensor(batch["input_lengths"], dtype=tf.int32),
        tf.convert_to_tensor(batch["label_lengths"], dtype=tf.int32),
    )


def run_training_smoke_test(
    train_dataframe,
    validation_dataframe,
    vocabulary,
    train_batches_to_test=2,
    validation_batches_to_test=1,
):
    """
    Test the complete training and validation pipeline on a few batches.
    This function does not start full dataset training.
    """

    print("\n========== INITIALIZING TRAINING PIPELINE ==========")

    train_generator = WordDataGenerator(
        dataframe=train_dataframe,
        vocabulary=vocabulary,
        batch_size=BATCH_SIZE,
        shuffle=True,
        random_state=42,
    )

    validation_generator = WordDataGenerator(
        dataframe=validation_dataframe,
        vocabulary=vocabulary,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = build_crnn_model(
        num_classes=vocabulary.num_classes,
        lstm_units=128,
    )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE,
        clipnorm=GRADIENT_CLIP_NORM,
    )

    print(f"Model parameters: {model.count_params():,}")
    print(f"Optimizer: Adam")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Gradient clipping norm: {GRADIENT_CLIP_NORM}")
    print(f"Batch size: {BATCH_SIZE}")

    initial_weights = model.trainable_variables[0].numpy().copy()

    print("\n========== TRAINING SMOKE TEST ==========")

    training_losses = []

    for batch_number, batch in enumerate(train_generator):
        if batch_number >= train_batches_to_test:
            break

        tensors = convert_batch_to_tensors(batch)

        loss = train_step(
            model,
            optimizer,
            *tensors,
        )

        loss_value = float(loss.numpy())
        training_losses.append(loss_value)

        print(
            f"Training batch {batch_number + 1}: "
            f"CTC loss = {loss_value:.6f}"
        )

    if not training_losses:
        raise RuntimeError("No training batches were processed.")

    updated_weights = model.trainable_variables[0].numpy()

    weights_changed = not np.array_equal(
        initial_weights,
        updated_weights,
    )

    if not weights_changed:
        raise RuntimeError(
            "Model weights did not change after optimizer updates."
        )

    print("\n========== VALIDATION SMOKE TEST ==========")

    validation_losses = []

    for batch_number, batch in enumerate(validation_generator):
        if batch_number >= validation_batches_to_test:
            break

        tensors = convert_batch_to_tensors(batch)

        loss = validation_step(
            model,
            *tensors,
        )

        loss_value = float(loss.numpy())
        validation_losses.append(loss_value)

        print(
            f"Validation batch {batch_number + 1}: "
            f"CTC loss = {loss_value:.6f}"
        )

    if not validation_losses:
        raise RuntimeError("No validation batches were processed.")

    mean_training_loss = float(np.mean(training_losses))
    mean_validation_loss = float(np.mean(validation_losses))

    print("\n========== TRAINING PIPELINE REPORT ==========")
    print(f"Training batches completed: {len(training_losses)}")
    print(f"Validation batches completed: {len(validation_losses)}")
    print(f"Mean training loss: {mean_training_loss:.6f}")
    print(f"Mean validation loss: {mean_validation_loss:.6f}")
    print(f"Model weights updated: {weights_changed}")

    print("\n========== FINAL VALIDATION ==========")
    print("Training forward/backward pass: PASS")
    print("Optimizer weight update: PASS")
    print("Validation forward pass: PASS")
    print("Finite training and validation losses: PASS")

    print("\nTraining pipeline smoke test completed successfully!")

    return model, optimizer


if __name__ == "__main__":
    print("Loading verified IAM dataset...")

    dataframe = load_iam_metadata(verify_images=True)

    train_dataframe, validation_dataframe, test_dataframe = (
        split_by_writer(dataframe)
    )

    vocabulary = WordVocabulary.load()

    run_training_smoke_test(
        train_dataframe=train_dataframe,
        validation_dataframe=validation_dataframe,
        vocabulary=vocabulary,
        train_batches_to_test=2,
        validation_batches_to_test=1,
    )
