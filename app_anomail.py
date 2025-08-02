import streamlit as st
import joblib
import re
import nltk
from email import policy
from email.parser import BytesParser
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# NLTK download (kalau belum)
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Load model & vectorizer
model = joblib.load("best_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Preprocessing
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words("english"))
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)

# Ambil isi teks dari file .eml
def extract_text_from_eml(uploaded_file):
    try:
        email_obj = BytesParser(policy=policy.default).parse(uploaded_file)
        body = email_obj.get_body(preferencelist=('plain'))
        if body:
            return body.get_content()
        else:
            return None
    except Exception as e:
        return None

# Streamlit UI
st.title(" Deteksi Spam dari File Email (.eml)")
st.write("Upload file email asli (.eml) untuk dideteksi apakah **SPAM** atau **HAM**.")

uploaded_file = st.file_uploader(" Upload file .eml", type=["eml"])

if uploaded_file is not None:
    text_content = extract_text_from_eml(uploaded_file)

    if text_content:
        cleaned = preprocess_text(text_content)
        vectorized = vectorizer.transform([cleaned])
        pred = model.predict(vectorized)[0]
        label = " HAM (Email Normal)" if pred == 0 else " SPAM (Email Berbahaya)"
        
        st.subheader(" Isi Email (Teks):")
        st.code(text_content.strip()[:1000])  # tampilkan maksimal 1000 karakter
        st.success(f"Hasil Prediksi: **{label}**")
    else:
        st.error("Gagal membaca isi dari file .eml. Pastikan file tidak rusak dan berformat benar.")
