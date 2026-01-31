import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
from utils import clean_text

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = tf.keras.models.load_model(os.path.join(BASE_DIR, "spam_model.h5"))

with open(os.path.join(BASE_DIR, "tokenizer.pkl"), "rb") as f:
    tokenizer = pickle.load(f)

MAX_LEN = 100

@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "Spam Detection API running"})

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    if not data or "email" not in data:
        return jsonify({"error": "Email text is required"}), 400

    text = clean_text(data["email"])

    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding="post")

    prob = model.predict(padded)[0][0]
    label = "Spam" if prob > 0.5 else "Ham"

    return jsonify({
        "label": label,
        "confidence": round(float(prob) * 100, 2)
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
