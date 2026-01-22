import os
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse


import pickle
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

# -------------------
# Load model & tokenizer
# -------------------
model = load_model("model/best_model_v2.h5")  # path to your trained model file

# Load tokenizer (must be same used for training)
with open("model/tokenizer.pkl", "rb") as handle:
    tokenizer = pickle.load(handle)

# -------------------
# Prediction function
# -------------------
def predict_text(text):
    # Convert input text to sequence
    seq = tokenizer.texts_to_sequences([text])
    
    # IMPORTANT: Same maxlen as used in training
    MAX_LEN = 230   # <--- update if different in your notebook

    padded = pad_sequences(seq, maxlen=MAX_LEN, padding='post')

    prediction_a = model.predict(padded)[0]

    return prediction_a

# # -------------------
# # Test Prediction
# # -------------------
# if __name__ == "__main__":
#     text_input = input("Enter text to classify: ")
#     label, score = predict_text(text_input)
#     print(f"\nPrediction: {label}")
#     print(f"Confidence: {score:.4f}")






# Initialize FastAPI application
app = FastAPI()


def score_comment(comment):
    """
    Score a comment for toxicity using the pre-trained model.

    Args:
        comment (str): The text to be analyzed

    Returns:
        str: HTML-formatted string containing toxicity scores
    """
    results = predict_text(comment)
    label_columns = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']


    
    text = ''
    for idx, col in enumerate(label_columns):
        print(f"{str(col).capitalize()}: {results[idx]}")
        status = "Yes" if results[idx] >= 0.5 else "No"
        color = "red" if status == "Yes" else "green"
        text += f'<strong>{str(col).capitalize()}</strong>: <span style="color:{color};">{status}</span><br/>'
    
    return text

# Configure CORS for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict this in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/api/submit-request")
async def handle_submission(request: str = Form(...)):
    """
    Handle text analysis request and return toxicity scores.

    Args:
        request (str): The text content to analyze

    Returns:
        JSONResponse: Contains HTML-formatted toxicity scores
    """
    print(f"Received request content: {request}")
    start_time = time.time()
    output = score_comment(request)
    end_time = time.time()
    print(f"Processing time: {end_time - start_time:.4f} seconds")
    
    return JSONResponse(
        content={"message": output},
        status_code=200
    )