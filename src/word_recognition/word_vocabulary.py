
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_VOCABULARY_PATH = (
    PROJECT_ROOT
    / "models"
    / "word_recognition"
    / "vocabulary.json"
)


class WordVocabulary:
    """Character-to-index mapping for CRNN and CTC word recognition."""

    BLANK_INDEX = 0

    def __init__(self, characters):
        characters = list(characters)

        if len(characters) != len(set(characters)):
            raise ValueError("Vocabulary contains duplicate characters.")

        if not characters:
            raise ValueError("Vocabulary cannot be empty.")

        self.characters = characters

        self.char_to_index = {
            character: index + 1
            for index, character in enumerate(characters)
        }

        self.index_to_char = {
            index: character
            for character, index in self.char_to_index.items()
        }

    @property
    def num_classes(self):
        """Number of output classes, including CTC blank."""
        return len(self.characters) + 1

    def encode(self, text):
        """Convert a transcription into integer character labels."""
        unknown = set(text) - set(self.char_to_index)

        if unknown:
            raise ValueError(
                f"Unknown characters in transcription: {repr(unknown)}"
            )

        return [
            self.char_to_index[character]
            for character in text
        ]

    def decode(self, indices):
        """Convert integer character labels back into text."""
        result = []

        for index in indices:
            index = int(index)

            if index == self.BLANK_INDEX:
                continue

            if index not in self.index_to_char:
                raise ValueError(f"Unknown character index: {index}")

            result.append(self.index_to_char[index])

        return "".join(result)

    def save(self, file_path=DEFAULT_VOCABULARY_PATH):
        """Save vocabulary while preserving character-index ordering."""
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "blank_index": self.BLANK_INDEX,
            "characters": self.characters,
            "num_classes": self.num_classes,
            "char_to_index": self.char_to_index,
        }

        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=4,
            )

        return file_path

    @classmethod
    def load(cls, file_path=DEFAULT_VOCABULARY_PATH):
        """Load a previously saved vocabulary."""
        file_path = Path(file_path)

        if not file_path.is_file():
            raise FileNotFoundError(
                f"Vocabulary file not found: {file_path}"
            )

        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        if data.get("blank_index") != cls.BLANK_INDEX:
            raise ValueError("Unsupported CTC blank index.")

        vocabulary = cls(data["characters"])

        if data.get("num_classes") != vocabulary.num_classes:
            raise ValueError("Vocabulary class count does not match.")

        if data.get("char_to_index") != vocabulary.char_to_index:
            raise ValueError("Character-index mapping is inconsistent.")

        return vocabulary


def build_vocabulary(training_dataframe):
    """Build vocabulary exclusively from training transcriptions."""
    if training_dataframe.empty:
        raise ValueError("Training dataframe is empty.")

    characters = sorted(
        set("".join(training_dataframe["transcription"].astype(str)))
    )

    return WordVocabulary(characters)


if __name__ == "__main__":
    from src.word_recognition.iam_dataset import (
        load_iam_metadata,
        split_by_writer,
    )

    print("Loading IAM training data...")

    dataframe = load_iam_metadata()
    train, validation, test = split_by_writer(dataframe)

    vocabulary = build_vocabulary(train)

    saved_path = vocabulary.save()

    print("\n========== WORD VOCABULARY REPORT ==========")
    print("Unique characters:", len(vocabulary.characters))
    print("CTC blank index:", vocabulary.BLANK_INDEX)
    print("Total output classes:", vocabulary.num_classes)
    print("Characters:", repr("".join(vocabulary.characters)))
    print("Saved vocabulary:", saved_path)

    print("\n========== ENCODING TEST ==========")

    sample_text = "Marriage-Go-Round"
    encoded = vocabulary.encode(sample_text)
    decoded = vocabulary.decode(encoded)

    print("Original:", sample_text)
    print("Encoded:", encoded)
    print("Decoded:", decoded)
    print("Encoding successful:", sample_text == decoded)

    print("\n========== SAVE AND LOAD TEST ==========")

    loaded_vocabulary = WordVocabulary.load(saved_path)

    print(
        "Loaded vocabulary matches:",
        loaded_vocabulary.char_to_index == vocabulary.char_to_index,
    )

    print("\nVocabulary implementation test completed!")
