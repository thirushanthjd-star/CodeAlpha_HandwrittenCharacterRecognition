
import os
import html
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import streamlit as st
import tensorflow as tf
import numpy as np

from PIL import Image
from streamlit_drawable_canvas import st_canvas

from src.image_preprocessing import preprocess_user_image
from src.prediction import predict_top3
from src.word_recognition.word_inference import (
    load_word_model,
    recognize_word,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Handwriting Recognition",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# --------------------------------------------------
# CUSTOM CSS
# SAGE GREEN + WARM IVORY + MUSTARD GOLD
# --------------------------------------------------

st.markdown(
    """
    <style>

    :root {
        --background: #F5F1E8;
        --card: #FFFFFF;
        --primary: #718873;
        --primary-hover: #5F765F;
        --button: #A77B35;
        --button-hover: #896329;
        --heading: #34483A;
        --text: #465347;
        --border: #E2DED3;
        --pale-sage: #E6E9DD;
    }

    .stApp {
        background-color: #F5F1E8;
        color: #465347;
    }

    .block-container {
        max-width: 1380px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }

    .main-title {
        color: #34483A;
        font-size: 2.5rem;
        font-weight: 750;
        text-align: center;
        letter-spacing: -0.8px;
        margin-bottom: 2rem;
    }

    .section-title {
        color: #34483A;
        font-size: 1.25rem;
        font-weight: 700;
        margin-bottom: 1rem;
    }

    .stApp p,
    .stApp label,
    .stApp li {
        color: #465347;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border: 1px solid #E2DED3;
        border-radius: 16px;
        padding: 1.25rem;
        box-shadow: 0 3px 12px rgba(52, 72, 58, 0.06);
    }

    div[data-testid="stRadio"] label {
        color: #34483A;
    }

    div[data-testid="stRadio"] input {
        accent-color: #718873;
    }

    div[role="radiogroup"] {
        gap: 0.6rem;
    }

    div[role="radiogroup"] label {
        background-color: #FFFFFF;
        border: 1px solid #DDDCCF;
        border-radius: 10px;
        padding: 0.55rem 0.9rem;
        transition: background-color 0.2s ease;
    }

    div[role="radiogroup"] label:hover {
        background-color: #E6E9DD;
        border-color: #A8B6A2;
    }

    /* Recognize button - Mustard Gold */

    .stButton > button {
        background-color: #A77B35;
        color: #FFFFFF;
        border: 1px solid #A77B35;
        border-radius: 10px;
        min-height: 46px;
        font-weight: 700;
        transition: background-color 0.2s ease;
    }

    .stButton > button:hover {
        background-color: #896329;
        color: #FFFFFF;
        border-color: #896329;
    }

    .stButton > button:focus {
        color: #FFFFFF;
        box-shadow: 0 0 0 2px #E8D8B5;
    }

    div[data-testid="stFileUploader"] section {
        background-color: #FAF9F5;
        border: 1px dashed #B8C2B0;
        border-radius: 12px;
    }

    div[data-testid="stFileUploader"] section:hover {
        border-color: #718873;
    }

    div[data-testid="stFileUploader"] label {
        color: #34483A;
    }

    .result-text {
        display: flex;
        align-items: center;
        justify-content: center;
        min-height: 115px;
        padding: 1.25rem;
        margin: 1rem 0;
        background-color: #E6E9DD;
        border: 1px solid #D5DDCE;
        border-radius: 14px;
        color: #34483A;
        font-size: 3rem;
        font-weight: 750;
        text-align: center;
        overflow-wrap: anywhere;
    }

    div[data-testid="stMetric"] {
        background-color: #F8F8F3;
        border: 1px solid #E2E5D9;
        border-radius: 12px;
        padding: 1rem;
    }

    div[data-testid="stMetricLabel"] {
        color: #718071;
    }

    div[data-testid="stMetricValue"] {
        color: #34483A;
    }

    div[data-testid="stProgress"] > div {
        background-color: #E7E9DF;
        border-radius: 10px;
    }

    div[data-testid="stProgress"] > div > div {
        background-color: #718873;
        border-radius: 10px;
    }

    div[data-testid="stAlert"] {
        border-radius: 10px;
    }

    div[data-testid="stAlert"] p {
        color: #465347;
    }

    div[data-testid="stImage"] img {
        border-radius: 10px;
    }

    div[data-testid="stFileUploader"] small {
        color: #718071;
    }

    footer {
        visibility: hidden;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

CHARACTER_MODEL_PATH = (
    PROJECT_ROOT / "models" / "best_model.keras"
)

WORD_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "word_recognition"
    / "best_word_crnn.keras"
)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_character_model():

    if not CHARACTER_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Character model not found: {CHARACTER_MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        CHARACTER_MODEL_PATH,
        compile=False,
    )


@st.cache_resource
def get_word_model():

    if not WORD_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Word model not found: {WORD_MODEL_PATH}"
        )

    return load_word_model()


# --------------------------------------------------
# PREDICTION FUNCTIONS
# --------------------------------------------------

def predict_character(image):

    model = load_character_model()

    processed_image = preprocess_user_image(image)

    predictions = predict_top3(
        model,
        processed_image,
    )

    return {
        "mode": "Character",
        "predictions": predictions,
        "processed_image": processed_image,
    }


def predict_word(image):

    model, vocabulary = get_word_model()

    result = recognize_word(
        image,
        model,
        vocabulary,
    )

    return {
        "mode": "Word",
        "text": result["text"],
    }


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "recognition_result" not in st.session_state:
    st.session_state.recognition_result = None


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">✍️ Handwriting Recognition</div>',
    unsafe_allow_html=True,
)


# --------------------------------------------------
# MODE SELECTION
# --------------------------------------------------

mode_col, input_col = st.columns(2)

with mode_col:

    st.markdown(
        '<div class="section-title">Recognition Mode</div>',
        unsafe_allow_html=True,
    )

    recognition_mode = st.radio(
        "Choose recognition mode",
        ["Character", "Word"],
        horizontal=True,
        key="recognition_mode",
    )


with input_col:

    st.markdown(
        '<div class="section-title">Input Method</div>',
        unsafe_allow_html=True,
    )

    input_method = st.radio(
        "Choose input method",
        ["Draw", "Upload"],
        horizontal=True,
        key="input_method",
    )


st.write("")


# --------------------------------------------------
# MAIN WORKSPACE
# --------------------------------------------------

input_column, result_column = st.columns(
    [1.1, 0.9],
    gap="large",
)


# --------------------------------------------------
# INPUT WORKSPACE
# --------------------------------------------------

with input_column:

    with st.container(border=True):

        st.markdown(
            '<div class="section-title">Input Workspace</div>',
            unsafe_allow_html=True,
        )

        input_image = None

        # DRAW INPUT

        if input_method == "Draw":

            if recognition_mode == "Character":

                canvas_width = 650
                canvas_height = 300
                stroke_width = 12

            else:

                canvas_width = 650
                canvas_height = 190
                stroke_width = 8

            st.write(
                f"Write your {recognition_mode.lower()} "
                "in the drawing area."
            )

            canvas_result = st_canvas(
                fill_color="rgba(255, 255, 255, 0)",
                stroke_width=stroke_width,
                stroke_color="#000000",
                background_color="#FFFFFF",
                height=canvas_height,
                width=canvas_width,
                drawing_mode="freedraw",
                key=f"canvas_{recognition_mode}",
            )

            if canvas_result.image_data is not None:

                input_image = Image.fromarray(
                    canvas_result.image_data.astype(np.uint8)
                )

        # UPLOAD INPUT

        else:

            st.write(
                f"Upload an image containing a handwritten "
                f"{recognition_mode.lower()}."
            )

            uploaded_image = st.file_uploader(
                "Choose an image",
                type=["png", "jpg", "jpeg", "bmp"],
                key=f"upload_{recognition_mode}",
            )

            if uploaded_image is not None:

                input_image = Image.open(
                    uploaded_image
                ).convert("RGBA")

                st.image(
                    input_image,
                    caption="Uploaded Image",
                    use_container_width=True,
                )

        st.write("")

        # RECOGNIZE BUTTON

        if st.button(
            "Recognize",
            use_container_width=True,
        ):

            if input_image is None:

                st.warning(
                    "Please draw or upload an image first."
                )

            else:

                try:

                    with st.spinner(
                        "Recognizing handwriting..."
                    ):

                        if recognition_mode == "Character":

                            result = predict_character(
                                input_image
                            )

                        else:

                            result = predict_word(
                                input_image
                            )

                        st.session_state.recognition_result = result

                except Exception as error:

                    st.session_state.recognition_result = None

                    st.error(
                        f"Recognition failed: {error}"
                    )


# --------------------------------------------------
# RECOGNITION RESULT
# --------------------------------------------------

with result_column:

    with st.container(border=True):

        st.markdown(
            '<div class="section-title">Recognition Result</div>',
            unsafe_allow_html=True,
        )

        result = st.session_state.recognition_result

        if result is None:

            st.info(
                "Your recognition result will appear here."
            )

        elif result["mode"] != recognition_mode:

            st.info(
                "Draw or upload an image and click Recognize "
                "to generate a new result."
            )

        else:

            # CHARACTER RESULT

            if result["mode"] == "Character":

                predictions = result["predictions"]

                if predictions:

                    best_prediction = predictions[0]

                    predicted_character = html.escape(
                        str(best_prediction["character"])
                    )

                    confidence = float(
                        best_prediction["confidence"]
                    )

                    st.markdown(
                        f"""
                        <div class="result-text">
                            {predicted_character}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.metric(
                        "Confidence",
                        f"{confidence * 100:.2f}%",
                    )

                    st.write("")

                    st.markdown("**Top 3 Predictions**")

                    for index, prediction in enumerate(
                        predictions[:3],
                        start=1,
                    ):

                        character = html.escape(
                            str(prediction["character"])
                        )

                        probability = float(
                            prediction["confidence"]
                        )

                        st.write(
                            f"{index}. **{character}** — "
                            f"{probability * 100:.2f}%"
                        )

                        st.progress(
                            max(
                                0.0,
                                min(1.0, probability),
                            )
                        )

                else:

                    st.warning(
                        "No character prediction was generated."
                    )

            # WORD RESULT

            elif result["mode"] == "Word":

                recognized_text = html.escape(
                    str(result["text"])
                )

                if recognized_text.strip():

                    st.markdown(
                        f"""
                        <div class="result-text">
                            {recognized_text}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.success(
                        "Word recognition completed."
                    )

                else:

                    st.warning(
                        "The model could not recognize the word."
                    )
