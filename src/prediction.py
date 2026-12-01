
import numpy as np


# EMNIST ByClass contains 62 classes:
# 0-9: digits
# 10-35: uppercase letters
# 36-61: lowercase letters

CLASS_NAMES = (
    list("0123456789")
    + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    + list("abcdefghijklmnopqrstuvwxyz")
)


def predict_top3(model, image):
    """
    Predict a character and return its top 3 predictions.

    Expected input:
        A correctly oriented, normalized 28x28 image.
        Pixel values must be between 0 and 1.
    """

    image = np.asarray(image, dtype=np.float32)

    # Accept either (28, 28) or (28, 28, 1).
    if image.shape == (28, 28):
        image = np.expand_dims(image, axis=-1)

    if image.shape != (28, 28, 1):
        raise ValueError(
            f"Expected image shape (28, 28) or (28, 28, 1), "
            f"but received {image.shape}"
        )

    if not np.all(np.isfinite(image)):
        raise ValueError("Image contains invalid pixel values.")

    if image.min() < 0 or image.max() > 1:
        raise ValueError("Image pixel values must be between 0 and 1.")

    # Add batch dimension: (1, 28, 28, 1)
    image_batch = np.expand_dims(image, axis=0)

    probabilities = model.predict(image_batch, verbose=0)[0]

    # Get indices of the three highest probabilities.
    top_indices = np.argsort(probabilities)[-3:][::-1]

    results = []

    for index in top_indices:
        results.append({
            "character": CLASS_NAMES[index],
            "class_index": int(index),
            "confidence": float(probabilities[index])
        })

    return results
