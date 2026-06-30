import os
import joblib
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# =====================================
# TRAIN MODEL JIKA BELUM ADA
# =====================================

if not os.path.exists("model.pkl"):

    # Membaca dataset
    df = pd.read_csv(
        "SMSSpamCollection.txt",
        sep="\t",
        names=["label", "message"]
    )

    # Mengubah label menjadi angka
    df["label"] = df["label"].map({
        "ham": 0,
        "spam": 1
    })

    # TF-IDF
    vectorizer = TfidfVectorizer(stop_words="english")

    X = vectorizer.fit_transform(df["message"])
    y = df["label"]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Model Naive Bayes
    model = MultinomialNB()

    # Training
    model.fit(X_train, y_train)

    # Simpan model
    joblib.dump(model, "model.pkl")
    joblib.dump(vectorizer, "vectorizer.pkl")

else:
    # Load model jika sudah ada
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")


# =====================================
# STREAMLIT APP
# =====================================

st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="📧",
    layout="centered"
)

st.title("📧 SMS Spam Detection")

st.write("Masukkan pesan SMS untuk mengetahui apakah termasuk **Spam** atau **Bukan Spam (Ham)**.")

pesan = st.text_area(
    "Masukkan Pesan SMS",
    height=180
)

if st.button("Deteksi"):

    if pesan.strip() == "":
        st.warning("Silakan masukkan pesan terlebih dahulu.")

    else:

        data = vectorizer.transform([pesan])

        hasil = model.predict(data)[0]

        probabilitas = model.predict_proba(data)[0]

        st.subheader("Hasil Deteksi")

        if hasil == 1:
            st.error("🚫 Pesan termasuk **SPAM**")
        else:
            st.success("✅ Pesan termasuk **HAM (Bukan Spam)**")

        st.subheader("Probabilitas")

        st.write(f"Ham : **{probabilitas[0]:.2%}**")
        st.write(f"Spam : **{probabilitas[1]:.2%}**")

        st.progress(float(probabilitas[1]))