
import tensorflow as tf
from tensorflow.keras import layers, Model


IMAGE_HEIGHT = 64
IMAGE_CHANNELS = 1

# Two horizontal pooling operations reduce image width by 4.
WIDTH_DOWNSAMPLE_FACTOR = 4

DEFAULT_LSTM_UNITS = 128


def build_crnn_model(
    num_classes,
    image_height=IMAGE_HEIGHT,
    image_channels=IMAGE_CHANNELS,
    lstm_units=DEFAULT_LSTM_UNITS,
):
    """
    Build a CRNN model for isolated handwritten word recognition.

    Architecture:
        Input image
        -> CNN feature extractor
        -> Sequence conversion
        -> Bidirectional LSTM
        -> Character logits for CTC

    num_classes must include the CTC blank class at index 0.

    The model returns raw logits, not softmax probabilities.
    """

    if num_classes < 2:
        raise ValueError(
            "num_classes must include at least one character "
            "and the CTC blank class."
        )

    if image_height != 64:
        raise ValueError("This architecture currently expects height 64.")

    if image_channels != 1:
        raise ValueError("This architecture expects grayscale images.")

    if lstm_units < 1:
        raise ValueError("lstm_units must be positive.")

    inputs = layers.Input(
        shape=(image_height, None, image_channels),
        name="word_image",
    )

    # CNN Block 1
    x = layers.Conv2D(
        32,
        kernel_size=3,
        padding="same",
        use_bias=False,
        name="conv1",
    )(inputs)

    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.ReLU(name="relu1")(x)

    x = layers.MaxPooling2D(
        pool_size=(2, 2),
        name="pool1",
    )(x)

    # CNN Block 2
    x = layers.Conv2D(
        64,
        kernel_size=3,
        padding="same",
        use_bias=False,
        name="conv2",
    )(x)

    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.ReLU(name="relu2")(x)

    x = layers.MaxPooling2D(
        pool_size=(2, 2),
        name="pool2",
    )(x)

    # CNN Block 3
    x = layers.Conv2D(
        128,
        kernel_size=3,
        padding="same",
        use_bias=False,
        name="conv3",
    )(x)

    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.ReLU(name="relu3")(x)

    x = layers.MaxPooling2D(
        pool_size=(2, 1),
        name="pool3",
    )(x)

    # CNN Block 4
    x = layers.Conv2D(
        128,
        kernel_size=3,
        padding="same",
        use_bias=False,
        name="conv4",
    )(x)

    x = layers.BatchNormalization(name="bn4")(x)
    x = layers.ReLU(name="relu4")(x)

    x = layers.MaxPooling2D(
        pool_size=(2, 1),
        name="pool4",
    )(x)

    # Convert CNN feature maps into a time sequence.
    # (batch, height, width, channels)
    # -> (batch, width, height, channels)
    x = layers.Permute(
        (2, 1, 3),
        name="width_first_sequence",
    )(x)

    # Height is now 4, channels are 128.
    # Each time step contains 4 * 128 = 512 features.
    x = layers.Reshape(
        (-1, 4 * 128),
        name="sequence_features",
    )(x)

    # Bidirectional sequence learning.
    x = layers.Bidirectional(
        layers.LSTM(
            lstm_units,
            return_sequences=True,
            name="forward_lstm",
        ),
        name="bidirectional_lstm",
    )(x)

    # Raw character logits.
    # Class index 0 is reserved for the CTC blank.
    outputs = layers.Dense(
        num_classes,
        activation=None,
        name="character_logits",
    )(x)

    return Model(
        inputs=inputs,
        outputs=outputs,
        name="IAM_CRNN",
    )


def calculate_output_lengths(image_widths):
    """
    Calculate valid sequence lengths after CNN width downsampling.

    The two horizontal pooling layers reduce width by a factor of 4.
    """
    widths = tf.cast(image_widths, tf.int32)

    output_lengths = (
        widths // WIDTH_DOWNSAMPLE_FACTOR
    )

    return tf.maximum(output_lengths, 1)
