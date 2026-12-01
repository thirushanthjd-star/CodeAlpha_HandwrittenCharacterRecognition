
import shutil
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.word_recognition.crnn_model import build_crnn_model
from src.word_recognition.word_vocabulary import WordVocabulary


def run_checkpoint_test():

    print("\n========== CHECKPOINT TEST ==========")

    vocabulary = WordVocabulary.load()

    print("Vocabulary loaded successfully.")

    # Create a temporary directory so existing checkpoints
    # and trained models are never modified.
    with tempfile.TemporaryDirectory(
        prefix="crnn_checkpoint_test_"
    ) as temporary_directory:

        checkpoint_directory = Path(temporary_directory)

        # ---------------- MODEL ----------------

        model = build_crnn_model(
            num_classes=vocabulary.num_classes,
            lstm_units=128,
        )

        model(
            tf.zeros((1, 64, 64, 1), dtype=tf.float32),
            training=False,
        )

        print(f"Model parameters: {model.count_params():,}")

        # ---------------- OPTIMIZER ----------------

        optimizer = tf.keras.optimizers.Adam(
            learning_rate=0.0001,
            clipnorm=5.0,
        )

        optimizer.build(model.trainable_variables)

        print("Optimizer initialized.")

        # ---------------- VARIABLES ----------------

        epoch = tf.Variable(
            3,
            dtype=tf.int64,
            trainable=False,
        )

        best_loss = tf.Variable(
            45.678,
            dtype=tf.float32,
            trainable=False,
        )

        # ---------------- CHECKPOINT ----------------

        checkpoint = tf.train.Checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_validation_loss=best_loss,
        )

        manager = tf.train.CheckpointManager(
            checkpoint,
            str(checkpoint_directory),
            max_to_keep=2,
        )

        original_weights = [
            variable.numpy().copy()
            for variable in model.trainable_variables
        ]

        saved_path = manager.save(checkpoint_number=3)

        print(f"Checkpoint saved: {saved_path}")

        # ---------------- MODIFY MODEL ----------------

        for variable in model.trainable_variables:
            variable.assign(
                tf.zeros_like(variable)
            )

        epoch.assign(0)
        best_loss.assign(float("inf"))

        # ---------------- RESTORE ----------------

        restore_status = checkpoint.restore(saved_path)

        restore_status.assert_existing_objects_matched()

        restored_weights = [
            variable.numpy()
            for variable in model.trainable_variables
        ]

        weights_match = all(
            np.array_equal(original, restored)
            for original, restored in zip(
                original_weights,
                restored_weights,
            )
        )

        restored_epoch = int(epoch.numpy())
        restored_best_loss = float(best_loss.numpy())

        print("\n========== RESTORATION REPORT ==========")
        print(f"Model weights restored: {weights_match}")
        print(f"Restored epoch: {restored_epoch}")
        print(f"Restored best validation loss: {restored_best_loss}")

        # ---------------- VALIDATION ----------------

        assert weights_match, "Model weights were not restored correctly."

        assert restored_epoch == 3, "Epoch restoration failed."

        assert np.isclose(
            restored_best_loss,
            45.678,
        ), "Best validation loss restoration failed."

        print("\nCheckpoint saving: PASS")
        print("Model weight restoration: PASS")
        print("Epoch restoration: PASS")
        print("Best validation loss restoration: PASS")

        print("\nAll checkpoint tests passed!")


if __name__ == "__main__":
    run_checkpoint_test()
