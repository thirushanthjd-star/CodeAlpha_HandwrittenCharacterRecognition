
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import tensorflow_datasets as tfds


# --------------------------------------------------
# 1. Project paths and dataset configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

DATASET_NAME = "emnist/byclass"
NUM_CLASSES = 62

# EMNIST ByClass label mapping
CLASS_NAMES = (
    [str(i) for i in range(10)]
    + [chr(i) for i in range(ord("A"), ord("Z") + 1)]
    + [chr(i) for i in range(ord("a"), ord("z") + 1)]
)


# --------------------------------------------------
# 2. Load EMNIST ByClass
# --------------------------------------------------

print("\nLoading EMNIST ByClass dataset...")
print("The first run may take some time because the dataset")
print("needs to be downloaded.\n")

(train_dataset, test_dataset), dataset_info = tfds.load(
    DATASET_NAME,
    split=["train", "test"],
    as_supervised=True,
    with_info=True
)

print("Dataset loaded successfully!")


# --------------------------------------------------
# 3. Display dataset information
# --------------------------------------------------

print("\n========== DATASET INFORMATION ==========")

print("Dataset name:", dataset_info.name)
print("Number of classes:", dataset_info.features["label"].num_classes)

print(
    "Training images:",
    dataset_info.splits["train"].num_examples
)

print(
    "Testing images:",
    dataset_info.splits["test"].num_examples
)

print("Image shape:", dataset_info.features["image"].shape)

print("\n========== CLASS LABEL MAPPING ==========")

for label_id, character in enumerate(CLASS_NAMES):
    print(f"{label_id:2d} -> {character}")


# --------------------------------------------------
# 4. Inspect sample images
# --------------------------------------------------

print("\nInspecting sample images...")

plt.figure(figsize=(10, 10))

for index, (image, label) in enumerate(train_dataset.take(25)):
    image_array = image.numpy().squeeze()
    label_id = int(label.numpy())

    plt.subplot(5, 5, index + 1)
    plt.imshow(image_array, cmap="gray")
    plt.title(f"Label: {CLASS_NAMES[label_id]}")
    plt.axis("off")

plt.suptitle("EMNIST ByClass - Raw Sample Images")
plt.tight_layout()

sample_path = RESULTS_DIR / "emnist_samples.png"
plt.savefig(sample_path, dpi=150)
plt.show()

print("Sample images saved to:", sample_path)


# --------------------------------------------------
# 5. Inspect image values and dimensions
# --------------------------------------------------

sample_image, sample_label = next(iter(train_dataset))

image_array = sample_image.numpy()

print("\n========== IMAGE DETAILS ==========")
print("Image dimensions:", image_array.shape)
print("Image data type:", image_array.dtype)
print("Minimum pixel value:", np.min(image_array))
print("Maximum pixel value:", np.max(image_array))
print("Sample label ID:", int(sample_label.numpy()))
print("Sample character:", CLASS_NAMES[int(sample_label.numpy())])


# --------------------------------------------------
# 6. Calculate training class distribution
# --------------------------------------------------

print("\nCalculating class distribution...")
print("This step processes the training dataset and may take time.")

class_counts = np.zeros(NUM_CLASSES, dtype=np.int64)

for index, (_, label) in enumerate(tfds.as_numpy(train_dataset), start=1):
    class_counts[int(label)] += 1

    if index % 100000 == 0:
        print(f"Processed {index} training images...")

print("\n========== CLASS DISTRIBUTION ==========")

for label_id, count in enumerate(class_counts):
    print(f"{CLASS_NAMES[label_id]:>2}: {count}")

# Save class distribution chart
plt.figure(figsize=(16, 6))

plt.bar(CLASS_NAMES, class_counts)

plt.title("EMNIST ByClass - Training Class Distribution")
plt.xlabel("Character")
plt.ylabel("Number of Images")
plt.xticks(rotation=90)

plt.tight_layout()

distribution_path = RESULTS_DIR / "emnist_class_distribution.png"
plt.savefig(distribution_path, dpi=150)
plt.show()

print("\nClass distribution chart saved to:", distribution_path)

print("\n========== EXPLORATION COMPLETED ==========")
