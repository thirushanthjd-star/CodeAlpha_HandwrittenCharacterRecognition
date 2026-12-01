
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

from src.image_preprocessing import preprocess_user_image
from src.prediction import predict_top3


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "best_model.keras"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

print("\n========== USER IMAGE PREDICTION TEST ==========")

# 1. Load the trained model.
print("\nLoading trained CNN model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

# 2. Create a sample handwritten-style A image.
print("\nCreating sample handwritten image...")

image = Image.new("RGB", (150, 150), color="white")
draw = ImageDraw.Draw(image)

draw.line(
    [(35, 125), (75, 20), (115, 125)],
    fill="black",
    width=12
)

draw.line(
    [(52, 85), (98, 85)],
    fill="black",
    width=10
)

original_path = RESULTS_DIR / "sample_user_image.png"
image.save(original_path)

print("Original image saved:", original_path)

# 3. Preprocess the image.
print("\nPreprocessing image...")

processed_image = preprocess_user_image(image)

print("Processed image shape:", processed_image.shape)
print("Pixel range:", processed_image.min(), "to", processed_image.max())

# Save the processed image for visual inspection.
processed_visual = (processed_image[:, :, 0] * 255).astype(np.uint8)

processed_path = RESULTS_DIR / "processed_user_image.png"
Image.fromarray(processed_visual).save(processed_path)

print("Processed image saved:", processed_path)

# 4. Predict the character.
print("\nRunning CNN prediction...")

predictions = predict_top3(model, processed_image)

# 5. Display results.
print("\n========== PREDICTION RESULTS ==========")
print("Expected character: A")

for rank, result in enumerate(predictions, start=1):
    print(
        f"{rank}. {result['character']} "
        f"| Confidence: {result['confidence'] * 100:.2f}%"
    )

print("\n========== TEST COMPLETED ==========")
