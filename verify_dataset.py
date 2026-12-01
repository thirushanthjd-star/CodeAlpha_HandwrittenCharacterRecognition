
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from src.dataset import prepare_dataset


print("\n========== DATASET VERIFICATION ==========")

train_dataset, validation_dataset, test_dataset, dataset_info = (
    prepare_dataset()
)

print("\nChecking one training batch...")

images, labels = next(iter(train_dataset))

print("\nTraining batch details:")
print("Image shape:", images.shape)
print("Label shape:", labels.shape)
print("Image data type:", images.dtype)
print("Minimum pixel value:", float(images.numpy().min()))
print("Maximum pixel value:", float(images.numpy().max()))

print("\nChecking labels...")

print("Minimum label:", int(labels.numpy().min()))
print("Maximum label:", int(labels.numpy().max()))

print("\nChecking validation batch...")

validation_images, validation_labels = next(iter(validation_dataset))

print("Validation image shape:", validation_images.shape)
print("Validation label shape:", validation_labels.shape)

print("\nChecking official test batch...")

test_images, test_labels = next(iter(test_dataset))

print("Test image shape:", test_images.shape)
print("Test label shape:", test_labels.shape)

print("\n========== VERIFICATION COMPLETED ==========")
