# ===============================
# Fake News Detection - Model Training
# ===============================

import pandas as pd
import re
import nltk
import joblib

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Download stopwords (only first time)
nltk.download("stopwords")

# ===============================
# Load Dataset
# ===============================
df = pd.read_csv("news.csv")   # <-- MUST exist in same folder

print(df.head())
print("Dataset shape:", df.shape)

# ===============================
# Text Cleaning Function
# ===============================
ps = PorterStemmer()
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z ]", "", text)
    words = text.split()
    words = [ps.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

df["clean_text"] = df["text"].apply(clean_text)

# ===============================
# TF-IDF Vectorization
# ===============================
X = df["clean_text"]
y = df["label"]

tfidf = TfidfVectorizer(max_features=5000)
X_tfidf = tfidf.fit_transform(X)

print("TF-IDF shape:", X_tfidf.shape)

# ===============================
# Train-Test Split
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42
)

# ===============================
# Model Training
# ===============================
model = LogisticRegression()
model.fit(X_train, y_train)

print("Model training completed")

# ===============================
# Evaluation
# ===============================
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, zero_division=0))

# ===============================
# Save Model & Vectorizer
# ===============================
joblib.dump(model, "fake_news_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("\nModel and TF-IDF Vectorizer saved successfully")

# ===============================
# Test Prediction
# ===============================
sample_news = ["Government announces new education policy"]
sample_clean = [clean_text(sample_news[0])]
sample_vector = tfidf.transform(sample_clean)
prediction = model.predict(sample_vector)

print("\nPrediction Test:")
print("REAL NEWS" if prediction[0] == 1 else "FAKE NEWS")
