
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import tensorflow as tf

from src.dataset import prepare_dataset
from src.prediction import predict_top3


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "best_model.keras"

print("\n========== PREDICTION PIPELINE TEST ==========")

print("\nLoading trained model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

print("\nLoading official EMNIST test dataset...")
_, _, test_dataset, _ = prepare_dataset()

print("\nSelecting one test image...")
images, labels = next(iter(test_dataset))

sample_image = images[0].numpy()
actual_label = int(labels[0].numpy())

print("\nRunning prediction...")
predictions = predict_top3(model, sample_image)

print("\n========== PREDICTION RESULTS ==========")
print("Actual character:", predictions[0]["character"] if predictions[0]["class_index"] == actual_label else "See top 3 below")
print("Actual class index:", actual_label)

print("\nTop 3 predictions:")

for rank, result in enumerate(predictions, start=1):
    print(
        f"{rank}. {result['character']} "
        f"| Confidence: {result['confidence'] * 100:.2f}% "
        f"| Class index: {result['class_index']}"
    )

print("\nActual character:", (
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
)[actual_label])

print("\nPrediction pipeline test completed!")
