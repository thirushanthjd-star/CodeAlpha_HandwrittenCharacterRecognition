
import numpy as np
from PIL import Image, ImageDraw

from src.image_preprocessing import preprocess_user_image


print("\n========== IMAGE PREPROCESSING TEST ==========")

# Create a sample handwritten-style character image.
image = Image.new("RGB", (150, 150), color="white")
draw = ImageDraw.Draw(image)

# Draw a sample character.
draw.line(
    [(45, 25), (45, 120)],
    fill="black",
    width=12
)

draw.line(
    [(45, 25), (105, 25)],
    fill="black",
    width=12
)

draw.line(
    [(105, 25), (105, 120)],
    fill="black",
    width=12
)

print("\nOriginal image size:", image.size)

processed_image = preprocess_user_image(image)

print("Processed image shape:", processed_image.shape)
print("Data type:", processed_image.dtype)
print("Minimum pixel value:", processed_image.min())
print("Maximum pixel value:", processed_image.max())

assert processed_image.shape == (28, 28, 1)
assert processed_image.dtype == np.float32
assert 0.0 <= processed_image.min()
assert processed_image.max() <= 1.0

print("\nAll preprocessing checks passed!")
