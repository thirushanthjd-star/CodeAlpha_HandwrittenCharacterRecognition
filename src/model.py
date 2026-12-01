
import tensorflow as tf
from tensorflow.keras import layers, models


NUM_CLASSES = 62


def build_cnn_model():
    """
    Build a baseline CNN for EMNIST ByClass
    handwritten character classification.
    """

    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),

        # First convolution block
        layers.Conv2D(
            32,
            kernel_size=(3, 3),
            activation="relu",
            padding="same"
        ),
        layers.MaxPooling2D(pool_size=(2, 2)),

        # Second convolution block
        layers.Conv2D(
            64,
            kernel_size=(3, 3),
            activation="relu",
            padding="same"
        ),
        layers.MaxPooling2D(pool_size=(2, 2)),

        # Third convolution block
        layers.Conv2D(
            128,
            kernel_size=(3, 3),
            activation="relu",
            padding="same"
        ),

        # Classification layers
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),

        layers.Dense(NUM_CLASSES, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
