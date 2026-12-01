
import numpy as np
from PIL import Image, ImageOps


IMAGE_SIZE = 28
PADDING = 4


def preprocess_user_image(image):
    """
    Convert a user image into EMNIST-compatible input.

    Output:
        Shape: (28, 28, 1)
        Dtype: float32
        Background: black
        Character: white
        Pixel range: 0 to 1
    """

    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL Image or NumPy array.")

    # Convert to grayscale.
    image = ImageOps.grayscale(image)

    image_array = np.asarray(image, dtype=np.uint8)

    # Estimate background brightness using the image borders.
    border_pixels = np.concatenate([
        image_array[0, :],
        image_array[-1, :],
        image_array[:, 0],
        image_array[:, -1]
    ])

    background_brightness = np.median(border_pixels)

    # Ensure dark background and bright character.
    if background_brightness > 127:
        image = ImageOps.invert(image)

    image_array = np.asarray(image, dtype=np.uint8)

    # Detect character pixels.
    foreground = image_array > 30

    if not np.any(foreground):
        raise ValueError("No handwritten character detected.")

    rows = np.any(foreground, axis=1)
    columns = np.any(foreground, axis=0)

    top, bottom = np.where(rows)[0][[0, -1]]
    left, right = np.where(columns)[0][[0, -1]]

    cropped = image.crop((left, top, right + 1, bottom + 1))

    # Resize while preserving aspect ratio.
    width, height = cropped.size
    available_size = IMAGE_SIZE - (2 * PADDING)

    scale = available_size / max(width, height)

    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    resized = cropped.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Center on a black 28x28 canvas.
    canvas = Image.new(
        "L",
        (IMAGE_SIZE, IMAGE_SIZE),
        color=0
    )

    x = (IMAGE_SIZE - new_width) // 2
    y = (IMAGE_SIZE - new_height) // 2

    canvas.paste(resized, (x, y))

    # Normalize.
    result = np.asarray(canvas, dtype=np.float32) / 255.0

    # Add channel dimension.
    result = np.expand_dims(result, axis=-1)

    return result
