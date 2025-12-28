from flask import Flask, render_template, request
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download stopwords (only first time)
nltk.download('stopwords')

app = Flask(__name__)

# Load trained model & vectorizer
model = joblib.load("fake_news_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stop_words]
    return " ".join(words)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = ""
    if request.method == 'POST':
        news = request.form['news']
        cleaned = clean_text(news)
        vector = tfidf.transform([cleaned])
        result = model.predict(vector)[0]

        if result == 1:
            prediction = "REAL NEWS 🟢"
        else:
            prediction = "FAKE NEWS 🔴"

    return render_template('index.html', prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
