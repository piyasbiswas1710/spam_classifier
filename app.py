import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# ---------- Setup ----------
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))


def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = [i for i in text if i.isalnum()]

    y = [i for i in y if i not in stop_words and i not in string.punctuation]

    y = [ps.stem(i) for i in y]

    return " ".join(y)


tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

# ---------- Page config ----------
st.set_page_config(
    page_title="Spam Classifier",
    page_icon="📩",
    layout="centered"
)

# ---------- Header ----------
st.title("📩 Email / SMS Spam Classifier")
st.markdown(
    "Paste a message below and check whether it's **Spam** or **Not Spam**, "
    "powered by a TF-IDF + Naive Bayes model."
)
st.divider()

# ---------- Input ----------
input_sms = st.text_area("Enter the message", height=150, placeholder="Type or paste a message here...")

col1, col2 = st.columns([1, 4])
with col1:
    predict_clicked = st.button("🔍 Predict", use_container_width=True)

# ---------- Prediction ----------
if predict_clicked:
    if not input_sms.strip():
        st.warning("⚠️ Please enter a message before predicting.")
    else:
        transformed_sms = transform_text(input_sms)
        vector_input = tfidf.transform([transformed_sms])
        result = model.predict(vector_input)[0]

        st.divider()
        if result == 1:
            st.error("🚫 This message looks like **SPAM**.")
        else:
            st.success("✅ This message looks like **Not Spam**.")

# ---------- Footer ----------
st.divider()
st.caption("Built with TF-IDF + Bernoulli Naive Bayes · Portfolio Project")