
import math
from pathlib import Path

import numpy as np

from src.word_recognition.word_preprocessing import (
    pad_word_images,
    preprocess_word_image,
)
from src.word_recognition.word_vocabulary import WordVocabulary


class WordDataGenerator:
    """
    Loads IAM word images on demand and creates batches for CRNN + CTC.

    Each batch contains:
        images:        float32 [batch, 64, padded_width, 1]
        labels:        int32   [batch, maximum_label_length]
        input_lengths: int32   [batch]
        label_lengths: int32   [batch]
        texts:         original transcriptions
        word_ids:      IAM word identifiers
    """

    REQUIRED_COLUMNS = {"word_id", "image_path", "transcription"}

    def __init__(
        self,
        dataframe,
        vocabulary,
        batch_size=4,
        shuffle=True,
        random_state=42,
    ):
        if dataframe is None or dataframe.empty:
            raise ValueError("The supplied dataframe is empty.")

        missing_columns = self.REQUIRED_COLUMNS - set(dataframe.columns)

        if missing_columns:
            raise ValueError(
                f"Missing dataframe columns: {sorted(missing_columns)}"
            )

        if not isinstance(vocabulary, WordVocabulary):
            raise TypeError("vocabulary must be a WordVocabulary instance.")

        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        self.dataframe = dataframe.reset_index(drop=True).copy()
        self.vocabulary = vocabulary
        self.batch_size = batch_size
        self.shuffle = shuffle

        self.random_generator = np.random.default_rng(random_state)

        self._validate_transcriptions()

    def _validate_transcriptions(self):
        """Check that every transcription can be encoded."""
        for row in self.dataframe.itertuples(index=False):
            try:
                self.vocabulary.encode(str(row.transcription))
            except ValueError as error:
                raise ValueError(
                    f"Unsupported character in word {row.word_id}: "
                    f"{row.transcription!r}. {error}"
                ) from error

    def __len__(self):
        """Return the number of batches, including the final partial batch."""
        return math.ceil(len(self.dataframe) / self.batch_size)

    @staticmethod
    def _minimum_ctc_steps(label):
        """
        CTC requires one extra timestep for every adjacent repeated
        character in addition to the label length.
        """
        repeated_pairs = sum(
            label[index] == label[index - 1]
            for index in range(1, len(label))
        )

        return len(label) + repeated_pairs

    def _load_batch(self, batch_dataframe):
        images = []
        encoded_labels = []
        input_lengths = []
        label_lengths = []
        texts = []
        word_ids = []

        for row in batch_dataframe.itertuples(index=False):
            image_path = Path(row.image_path)
            text = str(row.transcription)

            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Word image not found for {row.word_id}: {image_path}"
                )

            image = preprocess_word_image(image_path)
            label = self.vocabulary.encode(text)

            # The CRNN reduces image width by a factor of four.
            output_length = image.shape[1] // 4

            if output_length < self._minimum_ctc_steps(label):
                raise ValueError(
                    f"Insufficient CTC timesteps for {row.word_id}. "
                    f"Word: {text!r}, output steps: {output_length}, "
                    f"required steps: {self._minimum_ctc_steps(label)}."
                )

            images.append(image)
            encoded_labels.append(label)
            input_lengths.append(output_length)
            label_lengths.append(len(label))
            texts.append(text)
            word_ids.append(row.word_id)

        # Pad images to a common batch width, divisible by four.
        padded_images, original_widths = pad_word_images(
            images,
            width_multiple=4,
        )

        # Pad character labels with the CTC blank index.
        maximum_label_length = max(label_lengths)

        padded_labels = np.full(
            (len(encoded_labels), maximum_label_length),
            self.vocabulary.BLANK_INDEX,
            dtype=np.int32,
        )

        for index, label in enumerate(encoded_labels):
            padded_labels[index, :len(label)] = label

        # Ensure image and label lengths match the actual batch.
        expected_lengths = original_widths // 4

        if not np.array_equal(
            expected_lengths,
            np.asarray(input_lengths, dtype=np.int32),
        ):
            raise RuntimeError("Incorrect CRNN input sequence lengths.")

        return {
            "images": padded_images.astype(np.float32, copy=False),
            "labels": padded_labels,
            "input_lengths": np.asarray(input_lengths, dtype=np.int32),
            "label_lengths": np.asarray(label_lengths, dtype=np.int32),
            "texts": texts,
            "word_ids": word_ids,
        }

    def __iter__(self):
        indices = np.arange(len(self.dataframe))

        if self.shuffle:
            self.random_generator.shuffle(indices)

        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start:start + self.batch_size]

            batch_dataframe = self.dataframe.iloc[batch_indices]

            yield self._load_batch(batch_dataframe)


if __name__ == "__main__":
    from src.word_recognition.iam_dataset import (
        load_iam_metadata,
        split_by_writer,
    )

    print("Loading and verifying IAM metadata...")

    dataframe = load_iam_metadata(verify_images=True)

    train_dataframe, validation_dataframe, test_dataframe = (
        split_by_writer(dataframe)
    )

    vocabulary = WordVocabulary.load()

    print("\n========== WORD DATA GENERATOR TEST ==========")
    print(f"Vocabulary characters: {len(vocabulary.characters)}")
    print(f"Output classes: {vocabulary.num_classes}")

    generator = WordDataGenerator(
        dataframe=train_dataframe,
        vocabulary=vocabulary,
        batch_size=4,
        shuffle=False,
    )

    print(f"Training samples: {len(train_dataframe):,}")
    print(f"Training batches: {len(generator):,}")
    print(f"Batch size: {generator.batch_size}")

    first_batch = next(iter(generator))

    print("\n========== FIRST BATCH REPORT ==========")
    print(f"Image batch shape: {first_batch['images'].shape}")
    print(f"Label batch shape: {first_batch['labels'].shape}")
    print(f"Input lengths: {first_batch['input_lengths']}")
    print(f"Label lengths: {first_batch['label_lengths']}")
    print(f"Transcriptions: {first_batch['texts']}")
    print(f"Word IDs: {first_batch['word_ids']}")

    print("\n========== BATCH VALIDATION ==========")

    assert first_batch["images"].dtype == np.float32
    assert first_batch["labels"].dtype == np.int32
    assert first_batch["input_lengths"].dtype == np.int32
    assert first_batch["label_lengths"].dtype == np.int32

    assert first_batch["images"].shape[0] == 4
    assert first_batch["images"].shape[1] == 64
    assert first_batch["images"].shape[2] % 4 == 0

    assert np.all(first_batch["input_lengths"] > 0)
    assert np.all(first_batch["label_lengths"] > 0)

    assert np.all(
        first_batch["input_lengths"]
        <= first_batch["images"].shape[2] // 4
    )

    print("Image dimensions: PASS")
    print("Image padding: PASS")
    print("Label encoding: PASS")
    print("CTC input lengths: PASS")
    print("CTC label lengths: PASS")

    print("\nWord data generator test completed successfully!")
