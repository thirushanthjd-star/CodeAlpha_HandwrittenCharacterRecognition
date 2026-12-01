
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow_datasets as tfds

from src.preprocessing import correct_emnist_orientation


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"

CLASS_NAMES = (
    [str(i) for i in range(10)]
    + [chr(i) for i in range(ord("A"), ord("Z") + 1)]
    + [chr(i) for i in range(ord("a"), ord("z") + 1)]
)


print("\nLoading EMNIST samples...")

dataset = tfds.load(
    "emnist/byclass",
    split="train",
    as_supervised=True,
    download=False
)

print("Applying orientation correction...")

plt.figure(figsize=(10, 10))

for index, (image, label) in enumerate(dataset.take(25)):
    image = image.numpy()
    label_id = int(label.numpy())

    corrected_image = correct_emnist_orientation(image)

    plt.subplot(5, 5, index + 1)
    plt.imshow(corrected_image.squeeze(), cmap="gray")
    plt.title(f"Label: {CLASS_NAMES[label_id]}")
    plt.axis("off")

plt.suptitle("EMNIST ByClass - Corrected Orientation")
plt.tight_layout()

output_path = RESULTS_DIR / "emnist_corrected_samples.png"

plt.savefig(output_path, dpi=150)
plt.show()

print("\nCorrected samples saved to:", output_path)
print("Orientation verification completed!")
