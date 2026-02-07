from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Load Model and Vectorizer
try:
    model = joblib.load('backend/model.pkl')
    vectorizer = joblib.load('backend/vectorizer.pkl')
except FileNotFoundError:
    print("Model or Vectorizer not found. Please run train_model.py first.")
    model = None
    vectorizer = None

# Ensure NLTK data is available (should be from training step)
try:
    processed_stopwords = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords')
    processed_stopwords = set(stopwords.words('english'))

stemmer = PorterStemmer()

def clean_text(text):
    text = re.sub(r'[^\w\s]', '', text)
    text = text.lower()
    text = " ".join([stemmer.stem(word) for word in text.split() if word not in processed_stopwords])
    return text

@app.route('/predict', methods=['POST'])
def predict():
    if not model or not vectorizer:
        return jsonify({'error': 'Model not loaded. Train the model first.'}), 500

    data = request.json
    review = data.get('review', '')

    if not review:
        return jsonify({'error': 'No review provided'}), 400

    cleaned = clean_text(review)
    features = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]
    
    # 0 = Genuine, 1 = Fake
    result = "Fake" if prediction == 1 else "Genuine"
    
    return jsonify({'prediction': result})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
