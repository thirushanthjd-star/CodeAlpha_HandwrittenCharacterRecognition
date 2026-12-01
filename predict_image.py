
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import sys
from pathlib import Path

import tensorflow as tf
from PIL import Image

from src.image_preprocessing import preprocess_user_image
from src.prediction import predict_top3


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "best_model.keras"
RESULTS_DIR = PROJECT_DIR / "results"


def main():

    if len(sys.argv) < 2:
        print(
            'Usage: python predict_image.py "path_to_image"'
        )
        return

    image_path = Path(sys.argv[1])

    if not image_path.is_file():
        print("Error: Image file not found:", image_path)
        return

    print("\n========== IMAGE PREDICTION ==========")

    print("\nLoading model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully!")

    print("\nLoading user image...")
    image = Image.open(image_path)

    print("Original image size:", image.size)

    print("\nPreprocessing image...")
    processed_image = preprocess_user_image(image)

    print("Processed shape:", processed_image.shape)

    RESULTS_DIR.mkdir(exist_ok=True)

    processed_visual = (
        processed_image[:, :, 0] * 255
    ).astype("uint8")

    processed_path = RESULTS_DIR / "latest_processed_image.png"
    Image.fromarray(processed_visual).save(processed_path)

    print("Processed image saved:", processed_path)

    print("\nPredicting character...")
    predictions = predict_top3(model, processed_image)

    print("\n========== TOP 3 PREDICTIONS ==========")

    for rank, result in enumerate(predictions, start=1):
        print(
            f"{rank}. {result['character']} "
            f"| Confidence: {result['confidence'] * 100:.2f}%"
        )

    print("\nPrediction completed!")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nPrediction failed:", error)
