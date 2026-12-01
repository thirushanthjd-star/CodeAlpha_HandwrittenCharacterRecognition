# Handwriting Recognition

A deep learning application for recognizing handwritten characters and complete words using CNN and CRNN architectures.

Built with Python, TensorFlow, Keras, and Streamlit.

## Features

- Handwritten character recognition (62 classes).
- Handwritten word recognition.
- Draw or upload handwriting images.
- Character prediction with confidence scores and top 3 predictions.
- Word transcription.
- Interactive Streamlit interface.

## Technologies

Python · TensorFlow · Keras · CNN · CRNN · BiLSTM · CTC · Streamlit

## Datasets and Models

| Recognition | Dataset | Architecture |
|---|---|---|
| Characters | EMNIST ByClass | CNN |
| Words | IAM Handwriting Database | CRNN + BiLSTM + CTC |

## Evaluation Results

**Character Recognition**

| Metric | Score |
|---|---:|
| Accuracy | 87.49% |
| Precision | 80.48% |
| Recall | 75.21% |
| F1-Score | 75.82% |

**Word Recognition**

| Metric | Score |
|---|---:|
| Exact Word Accuracy | 67.17% |
| Character Error Rate | 14.30% |
| Word Error Rate | 32.83% |

## Installation

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/CodeAlpha_HandwrittenCharacterRecognition.git
cd CodeAlpha_HandwrittenCharacterRecognition

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```text
CodeAlpha_HandwrittenCharacterRecognition/
├── app.py
├── train.py
├── evaluate.py
├── predict_image.py
├── requirements.txt
├── models/
│   ├── best_model.keras
│   └── word_recognition/
│       ├── best_word_crnn.keras
│       └── vocabulary.json
├── results/
└── src/
    ├── model.py
    ├── preprocessing.py
    ├── prediction.py
    └── word_recognition/
```

## Notes

- Pre-trained models are included.
- Training datasets are excluded.
- Datasets are required only for retraining or evaluation.
