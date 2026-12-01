
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import json
import tensorflow as tf

from src.model import build_cnn_model
from src.dataset import prepare_dataset


# --------------------------------------------------
# 1. Project paths and configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / "best_model.keras"
HISTORY_PATH = RESULTS_DIR / "training_history.json"

EPOCHS = 30

print("\n========== CNN TRAINING ==========")
print("Epochs:", EPOCHS)


# --------------------------------------------------
# 2. Reproducibility
# --------------------------------------------------

tf.keras.utils.set_random_seed(42)


# --------------------------------------------------
# 3. Load prepared datasets
# --------------------------------------------------

print("\nPreparing datasets...")

train_dataset, validation_dataset, test_dataset, dataset_info = (
    prepare_dataset()
)

print("\nDatasets loaded successfully!")


# --------------------------------------------------
# 4. Build model
# --------------------------------------------------

print("\nBuilding CNN model...")

model = build_cnn_model()

model.summary()


# --------------------------------------------------
# 5. Configure callbacks
# --------------------------------------------------

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(BEST_MODEL_PATH),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )
]


# --------------------------------------------------
# 6. Train model
# --------------------------------------------------

print("\nStarting CNN training...\n")

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)


# --------------------------------------------------
# 7. Save training history
# --------------------------------------------------

history_data = {
    key: [float(value) for value in values]
    for key, values in history.history.items()
}

with open(HISTORY_PATH, "w") as file:
    json.dump(history_data, file, indent=4)


# --------------------------------------------------
# 8. Save final model
# --------------------------------------------------

final_model_path = MODEL_DIR / "final_model.keras"

model.save(final_model_path)


# --------------------------------------------------
# 9. Display training results
# --------------------------------------------------

best_epoch = (
    max(
        range(len(history.history["val_accuracy"])),
        key=lambda i: history.history["val_accuracy"][i]
    ) + 1
)

best_val_accuracy = max(history.history["val_accuracy"])

print("\n========== TRAINING COMPLETED ==========")

print("Best epoch:", best_epoch)
print(f"Best validation accuracy: {best_val_accuracy:.4f}")

print("\nSaved files:")
print("Best model:", BEST_MODEL_PATH)
print("Final model:", final_model_path)
print("Training history:", HISTORY_PATH)

print("\nNext step: Evaluate the best model on the official test set.")
