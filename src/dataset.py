
import tensorflow as tf
import tensorflow_datasets as tfds

from src.preprocessing import preprocess_emnist_image


DATASET_NAME = "emnist/byclass"
BATCH_SIZE = 128
RANDOM_SEED = 42
SHUFFLE_BUFFER = 100_000


def prepare_dataset():
    """
    Load EMNIST ByClass and prepare training,
    validation and official test datasets.
    """

    print("\nLoading EMNIST ByClass...")

    (raw_train, raw_test), dataset_info = tfds.load(
        DATASET_NAME,
        split=["train", "test"],
        as_supervised=True,
        with_info=True,
        shuffle_files=False
    )

    total_train = dataset_info.splits["train"].num_examples
    total_test = dataset_info.splits["test"].num_examples

    train_count = int(total_train * 0.90)
    validation_count = total_train - train_count

    print("\nOriginal dataset information:")
    print("Total training images:", total_train)
    print("Total testing images:", total_test)

    print("\nCreating reproducible 90/10 split...")

    shuffled_train = raw_train.shuffle(
        buffer_size=min(total_train, SHUFFLE_BUFFER),
        seed=RANDOM_SEED,
        reshuffle_each_iteration=False
    )

    raw_train_split = shuffled_train.take(train_count)
    raw_validation_split = shuffled_train.skip(train_count)

    def preprocess_dataset(dataset):
        dataset = dataset.map(
            lambda image, label: (
                preprocess_emnist_image(image),
                tf.cast(label, tf.int32)
            ),
            num_parallel_calls=tf.data.AUTOTUNE
        )

        dataset = dataset.batch(BATCH_SIZE)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset

    train_dataset = preprocess_dataset(raw_train_split)
    validation_dataset = preprocess_dataset(raw_validation_split)
    test_dataset = preprocess_dataset(raw_test)

    print("\nDataset preparation completed!")

    print("\nPrepared dataset sizes:")
    print("Training images:", train_count)
    print("Validation images:", validation_count)
    print("Official test images:", total_test)

    return (
        train_dataset,
        validation_dataset,
        test_dataset,
        dataset_info
    )
