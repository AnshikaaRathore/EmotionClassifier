
import streamlit as st
import tensorflow as tf
import numpy as np
import pickle
import json
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Page configuration
st.set_page_config(
    page_title="Emotion Classifier",
    page_icon="😊",
    layout="centered"
)

# Load trained model and supporting files
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("model/emotion_lstm.keras")

    with open("model/tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    with open("model/metadata.json", "r") as f:
        metadata = json.load(f)

    return model, tokenizer, metadata


model, tokenizer, metadata = load_artifacts()

# Application heading
st.title("😊 Emotion Classifier")
st.subheader("Discover the emotion behind your text")

st.write(
    "Enter a sentence below and let the LSTM model "
    "predict whether it expresses anger, fear, or joy."
)

# User input
user_text = st.text_area(
    "Enter your text:",
    placeholder="Example: I am so happy today!",
    height=120
)

# Prediction
if st.button("Predict Emotion", type="primary"):

    if not user_text.strip():
        st.warning("Please enter some text first.")

    else:
        sequence = tokenizer.texts_to_sequences([user_text])

        if not sequence[0]:
            st.warning(
                "The model could not recognize any words "
                "from its vocabulary. Try different text."
            )

        else:
            padded = pad_sequences(
                sequence,
                maxlen=metadata["max_length"]
            )

            logits = model.predict(padded, verbose=0)
            probabilities = tf.nn.softmax(
                logits, axis=1
            ).numpy()[0]

            predicted_index = int(np.argmax(probabilities))
            predicted_emotion = metadata["classes"][predicted_index]

            st.success(f"Predicted Emotion: {predicted_emotion.upper()}")

            st.write("### Emotion Scores")

            for emotion, score in zip(
                metadata["classes"], probabilities
            ):
                st.write(f"**{emotion.capitalize()}** — {score * 100:.2f}%")
                st.progress(float(score))

            st.caption(
                "Scores are model outputs and should not be "
                "interpreted as guaranteed certainty."
            )
