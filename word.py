# --- STEP 1. Imports ---
import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import os

# --- Configuration ---
MODEL_PATH = "next_word_model.h5"
TEXT_PATH = "next_word.txt"

st.set_page_config(page_title="Next Word Predictor", page_icon="✍️", layout="centered")

# --- STEP 2. Load Model & Tokenizer ---
@st.cache_resource
def load_model_and_tokenizer():
    # Load model
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model file not found. Please make sure next_word_model.h5 exists.")
    
    # ✅ Added compile=False to avoid input_length issue
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    # Load or recreate tokenizer
    if not os.path.exists(TEXT_PATH):
        raise FileNotFoundError("Training text file not found. Please make sure next_word.txt exists.")
    
    with open(TEXT_PATH, 'r', encoding='utf-8') as f:
        text = f.read().lower()
    
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts([text])

    return model, tokenizer

# --- STEP 3. Predict Next Word ---
def predict_next_word(seed_text, model, tokenizer, max_len):
    token_list = tokenizer.texts_to_sequences([seed_text.lower()])[0]
    token_list = pad_sequences([token_list], maxlen=max_len - 1, padding='pre')
    predicted_probs = model.predict(token_list, verbose=0)
    predicted_index = np.argmax(predicted_probs)

    for word, index in tokenizer.word_index.items():
        if index == predicted_index:
            return word
    return None

# --- STEP 4. Streamlit Interface ---
st.title("✍️ Next Word Prediction App")
st.markdown("Enter a few words, and the model will predict the **next possible word** based on your trained dataset.")

try:
    model, tokenizer = load_model_and_tokenizer()
    max_len = model.layers[0].input_length + 1  # match training input length

    user_input = st.text_input("Enter your text:", placeholder="Type something...")

    if st.button("Predict Next Word", type="primary"):
        if user_input.strip():
            with st.spinner("Predicting..."):
                next_word = predict_next_word(user_input, model, tokenizer, max_len)
                if next_word:
                    st.success(f"**Predicted Next Word:** {next_word}")
                    st.write(f"📝 Complete Sentence: _{user_input} {next_word}_")
                else:
                    st.error("Unable to predict the next word. Try entering a longer or different phrase.")
        else:
            st.warning("Please enter some text first.")

except FileNotFoundError as e:
    st.error(str(e))
    st.info("Ensure the following files exist in your working directory:")
    st.code("next_word_model.h5")
    st.code("next_word.txt")

except Exception as e:
    st.error(f"An unexpected error occurred: {e}")
