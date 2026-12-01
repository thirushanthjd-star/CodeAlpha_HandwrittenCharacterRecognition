
import numpy as np
import tensorflow as tf


def correct_emnist_orientation(image):
    """Transpose EMNIST images into human-readable orientation."""

    if tf.is_tensor(image):
        if image.shape.rank == 2:
            return tf.transpose(image, perm=[1, 0])

        if image.shape.rank == 3:
            return tf.transpose(image, perm=[1, 0, 2])

    image = np.asarray(image)

    if image.ndim == 2:
        return np.transpose(image, (1, 0))

    if image.ndim == 3:
        return np.transpose(image, (1, 0, 2))

    raise ValueError(f"Unexpected image shape: {image.shape}")


def normalize_image(image):
    """Convert pixel values from 0-255 to float32 0-1."""

    if tf.is_tensor(image):
        return tf.cast(image, tf.float32) / 255.0

    image = np.asarray(image, dtype=np.float32)
    return image / 255.0


def preprocess_emnist_image(image):
    """Apply orientation correction and normalization."""

    image = correct_emnist_orientation(image)
    image = normalize_image(image)

    if tf.is_tensor(image):
        image = tf.ensure_shape(image, [28, 28, 1])

    return image
