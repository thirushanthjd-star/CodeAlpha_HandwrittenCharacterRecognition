
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


TARGET_HEIGHT = 64
IMAGE_CHANNELS = 1
PADDING_VALUE = 1.0  # White background after normalization


def preprocess_word_image(
    image_path,
    target_height=TARGET_HEIGHT,
):
    """
    Load and preprocess one IAM word image.

    - Converts to grayscale.
    - Preserves the original aspect ratio.
    - Resizes to the target height.
    - Normalizes pixel values to [0, 1].
    - Keeps the image width variable.
    - Does not crop or truncate the word.
    """
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("L")

    original_width, original_height = image.size

    if original_width <= 0 or original_height <= 0:
        raise ValueError(f"Invalid image dimensions: {image_path}")

    scale = target_height / original_height

    resized_width = max(
        1,
        round(original_width * scale),
    )

    image = image.resize(
        (resized_width, target_height),
        Image.Resampling.LANCZOS,
    )

    image_array = np.asarray(
        image,
        dtype=np.float32,
    ) / 255.0

    image_array = image_array[..., np.newaxis]

    return image_array


def pad_word_images(
    images,
    width_multiple=4,
    padding_value=PADDING_VALUE,
):
    """
    Right-pad variable-width word images into one batch.

    All images must have the same height and channel count.
    The final batch width is rounded up to width_multiple.
    """
    if not images:
        raise ValueError("Cannot pad an empty image batch.")

    heights = {image.shape[0] for image in images}
    channels = {image.shape[2] for image in images}

    if len(heights) != 1:
        raise ValueError("All images must have the same height.")

    if len(channels) != 1:
        raise ValueError("All images must have the same channel count.")

    if width_multiple < 1:
        raise ValueError("width_multiple must be at least 1.")

    maximum_width = max(image.shape[1] for image in images)

    padded_width = (
        (maximum_width + width_multiple - 1)
        // width_multiple
    ) * width_multiple

    batch = np.full(
        (
            len(images),
            next(iter(heights)),
            padded_width,
            next(iter(channels)),
        ),
        padding_value,
        dtype=np.float32,
    )

    original_widths = []

    for index, image in enumerate(images):
        width = image.shape[1]

        batch[index, :, :width, :] = image
        original_widths.append(width)

    return batch, np.asarray(original_widths, dtype=np.int32)


if __name__ == "__main__":
    from src.word_recognition.iam_dataset import load_iam_metadata

    dataframe = load_iam_metadata(verify_images=False)

    print("\n========== PREPROCESSING TEST ==========")

    successful = 0
    failed = []

    sample_records = dataframe.head(10)

    processed_images = []

    for _, row in sample_records.iterrows():
        try:
            image = preprocess_word_image(row["image_path"])
            processed_images.append(image)
            successful += 1

            print(
                f"{row['word_id']} | "
                f"Text: {row['transcription']} | "
                f"Processed shape: {image.shape}"
            )

        except Exception as error:
            failed.append((row["word_id"], str(error)))

    print("\n========== BATCH PADDING TEST ==========")

    if processed_images:
        batch, original_widths = pad_word_images(processed_images)

        print("Batch shape:", batch.shape)
        print("Original widths:", original_widths.tolist())
        print("Padded width:", batch.shape[2])
        print("Pixel minimum:", float(batch.min()))
        print("Pixel maximum:", float(batch.max()))

    print("\n========== TEST SUMMARY ==========")
    print("Successfully processed:", successful)
    print("Failed:", len(failed))

    for word_id, error in failed:
        print(word_id, "|", error)
