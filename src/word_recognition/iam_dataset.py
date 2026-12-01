
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IAM_ROOT = PROJECT_ROOT / "data" / "raw" / "iam"


def read_forms(forms_file):
    """Read form IDs and their corresponding writer IDs."""
    forms = {}

    with open(forms_file, "r", encoding="utf-8", errors="replace") as file:
        for line in file:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            parts = line.split()

            if len(parts) < 2:
                continue

            forms[parts[0]] = parts[1]

    if not forms:
        raise ValueError("No form records were found in forms.txt.")

    return forms


def read_word_annotations(words_file):
    """Read word-level annotations from words.txt."""
    records = []

    with open(words_file, "r", encoding="utf-8", errors="replace") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            parts = line.split()

            if len(parts) < 9:
                continue

            records.append({
                "word_id": parts[0],
                "segmentation_status": parts[1],
                "graylevel": int(parts[2]),
                "x": int(parts[3]),
                "y": int(parts[4]),
                "width": int(parts[5]),
                "height": int(parts[6]),
                "tag": parts[7],
                "transcription": parts[8],
                "annotation_line": line_number,
            })

    if not records:
        raise ValueError("No word annotations were found in words.txt.")

    return records


def build_image_path(iam_root, word_id):
    """Build the IAM word image path."""
    id_parts = word_id.split("-")

    if len(id_parts) < 4:
        return None

    form_id = "-".join(id_parts[:2])

    return (
        iam_root
        / "words"
        / id_parts[0]
        / form_id
        / f"{word_id}.png"
    )


def is_readable_image(image_path):
    """Check whether an image can be decoded by Pillow."""
    try:
        with Image.open(image_path) as image:
            image.verify()
        return True
    except Exception:
        return False


def load_iam_metadata(
    iam_root=DEFAULT_IAM_ROOT,
    segmentation_status="ok",
    verify_images=True,
):
    """
    Load IAM annotations, map images and writers,
    and optionally exclude missing or corrupted images.
    """
    iam_root = Path(iam_root)

    words_file = iam_root / "ascii" / "words.txt"
    forms_file = iam_root / "ascii" / "forms.txt"

    if not words_file.exists():
        raise FileNotFoundError(f"Missing annotation file: {words_file}")

    if not forms_file.exists():
        raise FileNotFoundError(f"Missing form file: {forms_file}")

    forms = read_forms(forms_file)
    annotations = read_word_annotations(words_file)

    rows = []
    missing_forms = 0
    missing_images = 0
    unreadable_images = 0
    filtered_segmentation = 0

    for record in annotations:
        if (
            segmentation_status is not None
            and record["segmentation_status"] != segmentation_status
        ):
            filtered_segmentation += 1
            continue

        word_id = record["word_id"]
        id_parts = word_id.split("-")

        if len(id_parts) < 4:
            continue

        form_id = "-".join(id_parts[:2])
        writer_id = forms.get(form_id)

        if writer_id is None:
            missing_forms += 1
            continue

        image_path = build_image_path(iam_root, word_id)

        if verify_images:
            if image_path is None or not image_path.is_file():
                missing_images += 1
                continue

            if not is_readable_image(image_path):
                unreadable_images += 1
                continue

        rows.append({
            **record,
            "form_id": form_id,
            "writer_id": writer_id,
            "image_path": str(image_path),
        })

    dataframe = pd.DataFrame(rows)

    if dataframe.empty:
        raise ValueError(
            "No usable IAM word records were loaded. "
            "Check the dataset directory and annotations."
        )

    if dataframe["word_id"].duplicated().any():
        raise ValueError("Duplicate word IDs were found.")

    print("\n========== IAM DATASET REPORT ==========")
    print(f"Total annotations: {len(annotations):,}")
    print(f"Filtered segmentation records: {filtered_segmentation:,}")
    print(f"Missing form mappings: {missing_forms:,}")
    print(f"Missing images: {missing_images:,}")
    print(f"Unreadable images: {unreadable_images:,}")
    print(f"Usable word images: {len(dataframe):,}")
    print(f"Unique writers: {dataframe['writer_id'].nunique():,}")
    print(
        f"Unique transcriptions: "
        f"{dataframe['transcription'].nunique():,}"
    )

    return dataframe


def split_by_writer(
    dataframe,
    test_size=0.10,
    validation_size=0.10,
    random_state=42,
):
    """
    Split data into training, validation and testing sets.
    Writer IDs are kept separate to prevent writer leakage.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be between 0 and 1.")

    if test_size + validation_size >= 1:
        raise ValueError(
            "Combined validation and test proportions must be below 1."
        )

    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )

    train_val_indices, test_indices = next(
        first_split.split(
            dataframe,
            groups=dataframe["writer_id"],
        )
    )

    train_val = dataframe.iloc[train_val_indices].copy()
    test = dataframe.iloc[test_indices].copy()

    relative_validation_size = validation_size / (1.0 - test_size)

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=relative_validation_size,
        random_state=random_state,
    )

    train_indices, validation_indices = next(
        second_split.split(
            train_val,
            groups=train_val["writer_id"],
        )
    )

    train = train_val.iloc[train_indices].copy()
    validation = train_val.iloc[validation_indices].copy()

    train_writers = set(train["writer_id"])
    validation_writers = set(validation["writer_id"])
    test_writers = set(test["writer_id"])

    if train_writers & validation_writers:
        raise RuntimeError("Writer overlap between training and validation.")

    if train_writers & test_writers:
        raise RuntimeError("Writer overlap between training and testing.")

    if validation_writers & test_writers:
        raise RuntimeError("Writer overlap between validation and testing.")

    print("\n========== WRITER-INDEPENDENT SPLIT ==========")

    for name, split in [
        ("Training", train),
        ("Validation", validation),
        ("Testing", test),
    ]:
        print(
            f"{name}: {len(split):,} images | "
            f"{split['writer_id'].nunique():,} writers"
        )

    print("\nWriter overlap: NONE")

    return train, validation, test


if __name__ == "__main__":
    dataframe = load_iam_metadata()
    train, validation, test = split_by_writer(dataframe)

    print("\n========== SAMPLE RECORDS ==========")

    print(
        dataframe[
            ["word_id", "writer_id", "transcription", "image_path"]
        ].head(10).to_string(index=False)
    )
