import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# Ensure NLTK data is downloaded
try:
    processed_stopwords = set(stopwords.words('english'))
except LookupError:
    try:
        import ssl
        try:
            _create_unverified_https_context = ssl._create_unverified_context
        except AttributeError:
            pass
        else:
            ssl._create_default_https_context = _create_unverified_https_context
        
        nltk.download('stopwords')
        processed_stopwords = set(stopwords.words('english'))
    except Exception as e:
        print(f"Warning: Failed to download stopwords: {e}. Using default list.")
        # concise list of common stopwords
        processed_stopwords = {"i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by", "for", "with", "about", "against", "between", "into", "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here", "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now"}

stop_words = processed_stopwords
stemmer = PorterStemmer()

def clean_text(text):
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    text = text.lower()  # Convert to lowercase
    text = " ".join([stemmer.stem(word) for word in text.split() if word not in stop_words])
    return text

def train_model():
    # Load dataset
    try:
        df = pd.read_csv('data/hotel_reviews.csv')
    except FileNotFoundError:
        print("Dataset not found. Please run download_data.py first.")
        return

    print("Data loaded. Sample:")
    print(df.head())

    # Check columns
    if 'text' not in df.columns or 'deceptive' not in df.columns:
        print("Dataset columns mismatch. Expected 'text' and 'deceptive'.")
        # Attempt to rename columns if possible or handle gracefully
        # For the synthetic dataset, we use 'text' and 'deceptive'
        pass

    # Preprocessing
    print("Preprocessing data...")
    df['cleaned_text'] = df['text'].apply(clean_text)

    # Feature Extraction
    print("Extracting features (TF-IDF)...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df['cleaned_text'])
    y = df['deceptive'].map({'truthful': 0, 'deceptive': 1}) # 0: Genuine, 1: Fake

    # Split Data (for evaluation only)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train Models
    print("Training Naive Bayes...")
    nb_model = MultinomialNB()
    nb_model.fit(X_train, y_train) # Train on split first for metrics
    nb_pred = nb_model.predict(X_test)

    print("Training Logistic Regression...")
    lr_model = LogisticRegression()
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)

    # Evaluation
    print("\n--- Naive Bayes Results (Test Set) ---")
    print("Accuracy:", accuracy_score(y_test, nb_pred))
    print(classification_report(y_test, nb_pred))

    print("\n--- Logistic Regression Results (Test Set) ---")
    print("Accuracy:", accuracy_score(y_test, lr_pred))
    print(classification_report(y_test, lr_pred))

    # FINAL TRAINING ON FULL DATASET FOR DEMO
    print("Retraining best model on FULL dataset for production...")
    # Choose best model (default to NB for text usually better on small data)
    final_model = MultinomialNB()
    final_model.fit(X, y)

    joblib.dump(final_model, 'backend/model.pkl')
    joblib.dump(vectorizer, 'backend/vectorizer.pkl')
    print("Final Model and vectorizer saved successfully.")

if __name__ == "__main__":
    train_model()
