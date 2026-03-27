import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

# ---------------- SAMPLE DATA ----------------
texts = [
    "Government announces new policy for development",
    "Breaking: Scientists discover new vaccine",
    "New education reforms introduced by ministry",
    "Stock market shows steady growth this year",
    "Shocking! Earn money instantly with this trick",
    "Click here to become rich overnight",
    "This is fake news and misleading information",
    "You won’t believe what happened next!"
]

labels = [1, 1, 1, 1, 0, 0, 0, 0]  # 1 = Real, 0 = Fake

# ---------------- TRAIN MODELS ----------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

nb_model = MultinomialNB()
lr_model = LogisticRegression()
svm_model = SVC(probability=True)

nb_model.fit(X, labels)
lr_model.fit(X, labels)
svm_model.fit(X, labels)

# ---------------- UI ----------------
st.set_page_config(page_title="Fake News Detector", layout="centered")

st.title("📰 Fake News Detection System")
st.write("Using Multiple Machine Learning Algorithms")

user_input = st.text_area("Enter news text:")

def show_result(pred, prob):
    if pred == 1:
        return f"🟢 Real News ({prob:.2f} confidence)"
    else:
        return f"🔴 Fake News ({prob:.2f} confidence)"

# ---------------- PREDICTION ----------------
if st.button("🔍 Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        input_vec = vectorizer.transform([user_input])

        nb_pred = nb_model.predict(input_vec)[0]
        nb_prob = max(nb_model.predict_proba(input_vec)[0])

        lr_pred = lr_model.predict(input_vec)[0]
        lr_prob = max(lr_model.predict_proba(input_vec)[0])

        svm_pred = svm_model.predict(input_vec)[0]
        svm_prob = max(svm_model.predict_proba(input_vec)[0])

        st.subheader("📊 Model Predictions")

        col1, col2, col3 = st.columns(3)

        col1.success("Naive Bayes")
        col1.write(show_result(nb_pred, nb_prob))

        col2.info("Logistic Regression")
        col2.write(show_result(lr_pred, lr_prob))

        col3.warning("SVM")
        col3.write(show_result(svm_pred, svm_prob))

# ---------------- FOOTER ----------------
st.info("⚠️ This is a demo system and may not be 100% accurate.")