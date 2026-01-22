import pickle
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.metrics import classification_report, confusion_matrix

# -------------------------
# Load Model & Tokenizer
# -------------------------
model = load_model("model/best_model_v2.h5")

with open("model/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

MAX_LEN = 230  # same used during training

# -------------------------
# Load Test Data
# -------------------------
df = pd.read_csv("test.csv")  # UPDATE THIS FILE PATH

text_col = "comment_text"    # UPDATE if your text column name differs
label_names = ["toxic", "severe_toxic", "obscene",
               "threat", "insult", "identity_hate"]  # UPDATE if needed

X_test_text = df[text_col].astype(str).values
y_true = df[label_names].values.astype(int)

# -------------------------
# Preprocessing
# -------------------------
X_test_seq = tokenizer.texts_to_sequences(X_test_text)
X_test_pad = pad_sequences(X_test_seq, maxlen=MAX_LEN, padding="post")

# -------------------------
# Predictions
# -------------------------
y_pred_prob = model.predict(X_test_pad, batch_size=256)
y_pred = (y_pred_prob > 0.5).astype(int)  # threshold

# -------------------------
# Per-Label Metrics
# -------------------------
print("\n💡 Classification Report (Per Label):\n")
print(classification_report(y_true, y_pred, target_names=label_names))

# -------------------------
# Confusion Matrix Per Label
# -------------------------
print("\n📊 Confusion Matrices Per Label:\n")
for i, label in enumerate(label_names):
    cm = confusion_matrix(y_true[:, i], y_pred[:, i])
    tn, fp, fn, tp = cm.ravel()
    print(f"--- {label} ---")
    print(f"TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    print(cm, "\n")
