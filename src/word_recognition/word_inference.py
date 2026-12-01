
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

from src.word_recognition.word_preprocessing import (
    TARGET_HEIGHT,
    pad_word_images,
)
from src.word_recognition.crnn_model import (
    build_crnn_model,
    calculate_output_lengths,
)
from src.word_recognition.word_vocabulary import WordVocabulary


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "word_recognition"
    / "best_word_crnn.keras"
)

VOCABULARY_PATH = (
    PROJECT_ROOT
    / "models"
    / "word_recognition"
    / "vocabulary.json"
)


def preprocess_word_input(image, target_height=TARGET_HEIGHT):
    """
    Preprocess an uploaded or drawn word image.

    Expected convention:
        White background
        Dark handwriting
        Grayscale
        Pixel values between 0 and 1

    Returns:
        Float32 array with shape (64, variable_width, 1).
    """

    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    if not isinstance(image, Image.Image):
        raise TypeError(
            "Input must be a PIL Image or NumPy array."
        )

    image = ImageOps.exif_transpose(image).convert("L")

    if image.width <= 0 or image.height <= 0:
        raise ValueError("Invalid image dimensions.")

    # Detect foreground using the border brightness.
    image_array = np.asarray(image, dtype=np.uint8)

    border_pixels = np.concatenate([
        image_array[0, :],
        image_array[-1, :],
        image_array[:, 0],
        image_array[:, -1],
    ])

    background_brightness = np.median(border_pixels)

    # Training images use white background and dark handwriting.
    if background_brightness < 127:
        image = ImageOps.invert(image)

    image_array = np.asarray(image, dtype=np.uint8)

    # Detect dark handwriting.
    foreground = image_array < 245

    if not np.any(foreground):
        raise ValueError(
            "No handwritten word detected. "
            "Please draw or upload a word."
        )

    rows = np.any(foreground, axis=1)
    columns = np.any(foreground, axis=0)

    top, bottom = np.where(rows)[0][[0, -1]]
    left, right = np.where(columns)[0][[0, -1]]

    # Crop only the outer background.
    image = image.crop((
        left,
        top,
        right + 1,
        bottom + 1,
    ))

    original_width, original_height = image.size

    scale = target_height / original_height

    resized_width = max(
        1,
        round(original_width * scale),
    )

    image = image.resize(
        (resized_width, target_height),
        Image.Resampling.LANCZOS,
    )

    image_array = (
        np.asarray(image, dtype=np.float32) / 255.0
    )

    return image_array[..., np.newaxis]


def load_word_model():
    """
    Load the trained CRNN model and vocabulary.

    Raises a clear error if training has not saved the best model.
    """

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "The trained word-recognition model is not available yet.\n"
            f"Expected model: {MODEL_PATH}\n"
            "Please wait until CRNN training saves its best model."
        )

    vocabulary = WordVocabulary.load(VOCABULARY_PATH)

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
    )

    if model.output_shape[-1] != vocabulary.num_classes:
        raise ValueError(
            "Model output classes do not match the vocabulary."
        )

    return model, vocabulary


def greedy_ctc_decode(logits, sequence_length, vocabulary):
    """
    Decode raw CRNN logits using greedy CTC decoding.

    CTC blank index is 0.
    """

    logits = tf.convert_to_tensor(
        logits,
        dtype=tf.float32,
    )

    sequence_length = tf.convert_to_tensor(
        sequence_length,
        dtype=tf.int32,
    )

    decoded, _ = tf.nn.ctc_greedy_decoder(
        inputs=tf.transpose(logits, [1, 0, 2]),
        sequence_length=sequence_length,
        blank_index=WordVocabulary.BLANK_INDEX,
    )

    sparse_result = decoded[0]

    dense_result = tf.sparse.to_dense(
        sparse_result,
        default_value=-1,
    ).numpy()

    predictions = []

    for row in dense_result:
        valid_indices = row[row >= 0]

        predictions.append(
            vocabulary.decode(valid_indices)
        )

    return predictions


def recognize_word(image, model=None, vocabulary=None):
    """
    Recognize one handwritten word.

    The model and vocabulary can be supplied to reuse loaded objects.
    """

    if model is None or vocabulary is None:
        model, vocabulary = load_word_model()

    processed_image = preprocess_word_input(image)

    batch, original_widths = pad_word_images(
        [processed_image],
        width_multiple=4,
    )

    logits = model.predict(
        batch,
        verbose=0,
    )

    output_lengths = calculate_output_lengths(
        original_widths
    )

    predictions = greedy_ctc_decode(
        logits,
        output_lengths,
        vocabulary,
    )

    if not predictions or not predictions[0]:
        raise ValueError(
            "The model could not recognize this word. "
            "Try writing more clearly or uploading a clearer image."
        )

    return {
        "text": predictions[0],
        "processed_width": int(processed_image.shape[1]),
        "input_height": int(processed_image.shape[0]),
    }
