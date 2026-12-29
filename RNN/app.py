from pathlib import Path

import streamlit as st
from tensorflow.keras.datasets import imdb  # type: ignore
from tensorflow.keras.models import load_model  # type: ignore
from tensorflow.keras.preprocessing import sequence  # type: ignore

BASE_DIR = Path(__file__).resolve().parent

word_index = imdb.get_word_index()

reversed_words_index = {value: key for key, value in word_index.items()}

# Load pre-trained model
model = load_model(BASE_DIR / "simple_rnn_imdb.h5")


# Function to preprocess user input text
def preprocess_text(text):
    """
    Converts raw user text ( a movie review ) into a format that the RNN model can understand
    """
    words = text.lower().split()
    encoded_review = [
        (word_index[word] + 3)
        if (word in word_index and word_index[word] + 3 < 10000)
        else 2
        for word in words
    ]
    padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
    return padded_review


# Streamlit Interface
st.title(" IMDB Movie Review sentiment analysis")
st.write("Enter a movie review to classify it as 'positive' or 'negative'")
user_input = st.text_area("Movie Review")

if st.button("Classify"):
    preprocessed_input = preprocess_text(user_input)

    prediction = model.predict(preprocessed_input)

    sentiment = "Positive" if prediction[0][0] > 0.5 else "Negative"
    st.write(f"Sentiment:{sentiment}")
    st.write(f"Prediction Score: {prediction[0][0]}")
else:
    st.write("please enter a movie review above and click 'classify'")
