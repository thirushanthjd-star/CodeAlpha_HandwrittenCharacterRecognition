
from src.model import build_cnn_model


print("\nBuilding CNN model...")

model = build_cnn_model()

print("\n========== CNN MODEL SUMMARY ==========")

model.summary()

print("\n========== MODEL CONFIGURATION ==========")

print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
print("Number of classes:", model.output_shape[-1])
print("Optimizer:", model.optimizer.__class__.__name__)
print("Loss function:", model.loss)

print("\nCNN model created and compiled successfully!")
