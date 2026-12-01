
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from src.dataset import prepare_dataset


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_DIR / "models" / "best_model.keras"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

CLASS_NAMES = (
    [str(i) for i in range(10)]
    + [chr(i) for i in range(ord("A"), ord("Z") + 1)]
    + [chr(i) for i in range(ord("a"), ord("z") + 1)]
)

NUM_CLASSES = 62


# --------------------------------------------------
# 2. Check saved model
# --------------------------------------------------

print("\n========== MODEL EVALUATION ==========")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Best model not found: {MODEL_PATH}"
    )

print("\nLoading best saved model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")


# --------------------------------------------------
# 3. Load official test dataset
# --------------------------------------------------

print("\nLoading official EMNIST test dataset...")

_, _, test_dataset, dataset_info = prepare_dataset()

print("Official test dataset loaded!")
print(
    "Test image count:",
    dataset_info.splits["test"].num_examples
)


# --------------------------------------------------
# 4. Evaluate test loss
# --------------------------------------------------

print("\nCalculating test loss...")

test_loss, test_accuracy = model.evaluate(
    test_dataset,
    verbose=1
)


# --------------------------------------------------
# 5. Generate predictions
# --------------------------------------------------

print("\nGenerating predictions...")

y_true = np.concatenate([
    labels.numpy()
    for _, labels in test_dataset
])

y_probabilities = model.predict(
    test_dataset,
    verbose=1
)

y_pred = np.argmax(y_probabilities, axis=1)


# --------------------------------------------------
# 6. Calculate evaluation metrics
# --------------------------------------------------

accuracy = accuracy_score(y_true, y_pred)

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0
)

macro_precision = report["macro avg"]["precision"]
macro_recall = report["macro avg"]["recall"]
macro_f1 = report["macro avg"]["f1-score"]

print("\n========== OFFICIAL TEST RESULTS ==========")

print(f"Test Loss:       {test_loss:.4f}")
print(f"Test Accuracy:   {accuracy * 100:.2f}%")
print(f"Macro Precision: {macro_precision:.4f}")
print(f"Macro Recall:    {macro_recall:.4f}")
print(f"Macro F1-Score:  {macro_f1:.4f}")


# --------------------------------------------------
# 7. Save classification report
# --------------------------------------------------

report_df = pd.DataFrame(report).transpose()

report_path = RESULTS_DIR / "classification_report.csv"

report_df.to_csv(report_path)

print("\nClassification report saved:", report_path)


# --------------------------------------------------
# 8. Generate confusion matrix
# --------------------------------------------------

print("\nGenerating confusion matrix...")

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES))
)

plt.figure(figsize=(20, 17))

sns.heatmap(
    cm,
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES,
    annot=False,
    fmt="d"
)

plt.title("EMNIST ByClass - Confusion Matrix")
plt.xlabel("Predicted Character")
plt.ylabel("Actual Character")

plt.tight_layout()

confusion_path = RESULTS_DIR / "confusion_matrix.png"

plt.savefig(confusion_path, dpi=200)
plt.close()

print("Confusion matrix saved:", confusion_path)


# --------------------------------------------------
# 9. Save overall metrics
# --------------------------------------------------

metrics = {
    "test_loss": float(test_loss),
    "test_accuracy": float(accuracy),
    "macro_precision": float(macro_precision),
    "macro_recall": float(macro_recall),
    "macro_f1_score": float(macro_f1),
    "number_of_classes": NUM_CLASSES,
    "test_images": int(len(y_true))
}

metrics_path = RESULTS_DIR / "evaluation_metrics.json"

with open(metrics_path, "w") as file:
    json.dump(metrics, file, indent=4)


# --------------------------------------------------
# 10. Display most confused character pairs
# --------------------------------------------------

print("\n========== COMMON CHARACTER CONFUSIONS ==========")

confusion_copy = cm.copy()
np.fill_diagonal(confusion_copy, 0)

top_indices = np.argsort(confusion_copy.ravel())[::-1][:10]

for index in top_indices:
    actual, predicted = np.unravel_index(index, confusion_copy.shape)

    print(
        f"Actual: {CLASS_NAMES[actual]} | "
        f"Predicted: {CLASS_NAMES[predicted]} | "
        f"Count: {confusion_copy[actual, predicted]}"
    )


print("\n========== EVALUATION COMPLETED ==========")

print("Saved evaluation files:")
print("- classification_report.csv")
print("- confusion_matrix.png")
print("- evaluation_metrics.json")
