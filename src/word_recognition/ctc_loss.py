
import tensorflow as tf


def compute_ctc_loss(
    labels,
    logits,
    input_lengths,
    label_lengths,
    blank_index=0,
):
    """
    Calculate CTC loss for a batch of word images.

    Args:
        labels:
            Dense padded labels, shape [batch, max_label_length].
        logits:
            Raw CRNN output, shape [batch, time_steps, num_classes].
        input_lengths:
            Actual CRNN sequence length for each image.
        label_lengths:
            Actual transcription length for each word.
        blank_index:
            CTC blank class index.

    Returns:
        One CTC loss value per sample, shape [batch].
    """

    labels = tf.convert_to_tensor(labels, dtype=tf.int32)
    logits = tf.convert_to_tensor(logits, dtype=tf.float32)
    input_lengths = tf.convert_to_tensor(
        input_lengths,
        dtype=tf.int32,
    )
    label_lengths = tf.convert_to_tensor(
        label_lengths,
        dtype=tf.int32,
    )

    tf.debugging.assert_rank(labels, 2)
    tf.debugging.assert_rank(logits, 3)
    tf.debugging.assert_rank(input_lengths, 1)
    tf.debugging.assert_rank(label_lengths, 1)

    batch_size = tf.shape(logits)[0]
    num_classes = tf.shape(logits)[2]
    time_steps = tf.shape(logits)[1]

    tf.debugging.assert_equal(
        tf.shape(labels)[0],
        batch_size,
        message="Label and logits batch sizes do not match.",
    )

    tf.debugging.assert_equal(
        tf.shape(input_lengths)[0],
        batch_size,
        message="Input lengths batch size does not match.",
    )

    tf.debugging.assert_equal(
        tf.shape(label_lengths)[0],
        batch_size,
        message="Label lengths batch size does not match.",
    )

    tf.debugging.assert_greater_equal(blank_index, 0)
    tf.debugging.assert_less(blank_index, num_classes)

    tf.debugging.assert_positive(input_lengths)
    tf.debugging.assert_positive(label_lengths)

    tf.debugging.assert_less_equal(
        input_lengths,
        time_steps,
        message="An input length exceeds the CRNN output time steps.",
    )

    tf.debugging.assert_less_equal(
        label_lengths,
        tf.shape(labels)[1],
        message="A label length exceeds the padded label width.",
    )

    # The blank class must not appear inside actual transcriptions.
    label_mask = tf.sequence_mask(
        label_lengths,
        maxlen=tf.shape(labels)[1],
    )

    actual_labels = tf.boolean_mask(labels, label_mask)

    tf.debugging.assert_greater_equal(actual_labels, 0)
    tf.debugging.assert_less(actual_labels, num_classes)

    tf.debugging.assert_none_equal(
        actual_labels,
        blank_index,
        message="CTC blank index cannot appear in actual labels.",
    )

    losses = tf.nn.ctc_loss(
        labels=labels,
        logits=logits,
        label_length=label_lengths,
        logit_length=input_lengths,
        logits_time_major=False,
        blank_index=blank_index,
    )

    tf.debugging.assert_all_finite(
        losses,
        "CTC loss contains NaN or infinite values.",
    )

    return losses


if __name__ == "__main__":
    import numpy as np

    from src.word_recognition.iam_dataset import (
        load_iam_metadata,
        split_by_writer,
    )
    from src.word_recognition.word_vocabulary import WordVocabulary
    from src.word_recognition.word_data_generator import WordDataGenerator
    from src.word_recognition.crnn_model import build_crnn_model

    print("\n========== CTC LOSS TEST ==========")

    print("\nLoading verified IAM metadata...")

    dataframe = load_iam_metadata(verify_images=True)

    train_dataframe, validation_dataframe, test_dataframe = (
        split_by_writer(dataframe)
    )

    vocabulary = WordVocabulary.load()

    generator = WordDataGenerator(
        dataframe=train_dataframe,
        vocabulary=vocabulary,
        batch_size=4,
        shuffle=False,
    )

    batch = next(iter(generator))

    print("\nBuilding CRNN model...")

    model = build_crnn_model(
        num_classes=vocabulary.num_classes,
        lstm_units=128,
    )

    print(f"Model parameters: {model.count_params():,}")
    print(f"Output classes: {vocabulary.num_classes}")

    images = tf.convert_to_tensor(
        batch["images"],
        dtype=tf.float32,
    )

    labels = tf.convert_to_tensor(
        batch["labels"],
        dtype=tf.int32,
    )

    input_lengths = tf.convert_to_tensor(
        batch["input_lengths"],
        dtype=tf.int32,
    )

    label_lengths = tf.convert_to_tensor(
        batch["label_lengths"],
        dtype=tf.int32,
    )

    print("\nRunning forward pass and CTC loss...")

    with tf.GradientTape() as tape:
        logits = model(images, training=True)

        losses = compute_ctc_loss(
            labels=labels,
            logits=logits,
            input_lengths=input_lengths,
            label_lengths=label_lengths,
            blank_index=vocabulary.BLANK_INDEX,
        )

        mean_loss = tf.reduce_mean(losses)

    gradients = tape.gradient(
        mean_loss,
        model.trainable_variables,
    )

    valid_gradients = [
        gradient
        for gradient in gradients
        if gradient is not None
    ]

    if not valid_gradients:
        raise RuntimeError("No gradients were calculated.")

    for gradient in valid_gradients:
        tf.debugging.assert_all_finite(
            gradient,
            "A model gradient contains NaN or infinity.",
        )

    print("\n========== CTC LOSS REPORT ==========")
    print(f"Image batch shape: {images.shape}")
    print(f"CRNN output shape: {logits.shape}")
    print(f"Label batch shape: {labels.shape}")
    print(f"Input lengths: {input_lengths.numpy()}")
    print(f"Label lengths: {label_lengths.numpy()}")
    print(f"Individual CTC losses: {losses.numpy()}")
    print(f"Mean CTC loss: {mean_loss.numpy():.6f}")

    print("\n========== GRADIENT VALIDATION ==========")
    print(f"Trainable parameters: {len(model.trainable_variables)}")
    print(f"Parameters with gradients: {len(valid_gradients)}")

    assert logits.shape[0] == 4
    assert logits.shape[2] == vocabulary.num_classes
    assert np.isfinite(mean_loss.numpy())
    assert mean_loss.numpy() > 0

    print("Forward pass: PASS")
    print("CTC loss calculation: PASS")
    print("Gradient calculation: PASS")
    print("Gradient numerical validation: PASS")

    print("\nCTC loss test completed successfully!")
