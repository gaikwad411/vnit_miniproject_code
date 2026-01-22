import os

import numpy as np
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from tensorflow.keras.layers import TextVectorization

# Load and prepare data
df = pd.read_csv(os.path.join('data', 'train.csv'))
X = df['comment_text']
y = df[df.columns[2:]].values
MAX_FEATURES = 200000  # number of words in the vocab

# Load model and prepare vectorizer
#model = tf.keras.models.load_model('model/toxicity.h5')
model = tf.keras.models.load_model('model/best_model_v1.h5')

vectorizer = TextVectorization(
    max_tokens=MAX_FEATURES,
    output_sequence_length=1800,
    output_mode='int'
)
vectorizer.adapt(X.values)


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
    vectorized_comment = vectorizer([comment])
    results = model.predict(vectorized_comment)
    
    text = ''
    for idx, col in enumerate(df.columns[2:]):
        print(f"{str(col).capitalize()}: {results[0][idx]}")
        status = "Yes" if results[0][idx] >= 0.5 else "No"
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
    output = score_comment(request)
    
    return JSONResponse(
        content={"message": output},
        status_code=200
    )