
import streamlit as st
import pickle
import re
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# -------------------------------
# 1. Page Configuration
# -------------------------------

st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="centered"
)

# -------------------------------
# 2. Custom CSS
# -------------------------------

st.markdown("""
<style>

/* Main Background */
.stApp {
    background: linear-gradient(135deg, #0f172a, #172554);
    color: white;
}

/* Main Container */
.block-container {
    max-width: 750px;
    padding-top: 3rem;
    padding-bottom: 3rem;
}

/* Header */
.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #cbd5e1;
    font-size: 16px;
    margin-bottom: 35px;
}

/* Card */
.input-card {
    background: #1e293b;
    padding: 28px;
    border-radius: 18px;
    border: 1px solid #334155;
    margin-bottom: 20px;
}

/* Text Area */
.stTextArea textarea {
    background-color: #0f172a !important;
    color: white !important;
    border: 1px solid #475569 !important;
    border-radius: 10px !important;
    font-size: 16px !important;
}

.stTextArea textarea:focus {
    border: 1px solid #38bdf8 !important;
    box-shadow: 0 0 5px #38bdf8 !important;
}

/* Labels */
.stTextArea label {
    color: #e2e8f0 !important;
    font-weight: 600;
}

/* Button */
.stButton > button {
    width: 100%;
    height: 50px;
    border-radius: 10px;
    border: none;
    background: linear-gradient(90deg, #2563eb, #0ea5e9);
    color: white;
    font-size: 17px;
    font-weight: 700;
    transition: 0.3s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #0284c7);
    border: none;
    transform: translateY(-2px);
}

/* Result Boxes */
.result-spam {
    background: #450a0a;
    border: 1px solid #ef4444;
    padding: 22px;
    border-radius: 14px;
    text-align: center;
    color: #fecaca;
    margin-top: 25px;
}

.result-ham {
    background: #052e16;
    border: 1px solid #22c55e;
    padding: 22px;
    border-radius: 14px;
    text-align: center;
    color: #bbf7d0;
    margin-top: 25px;
}

/* Footer */
.footer {
    text-align: center;
    color: #94a3b8;
    font-size: 13px;
    margin-top: 50px;
}

/* Hide Streamlit Branding */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------
# 3. Download NLTK Resources
# -------------------------------

nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# -------------------------------
# 4. Load Model Files
# -------------------------------

try:
    with open("model/spam_model.pkl", "rb") as file:
        model = pickle.load(file)

    with open("model/tfidf_vectorizer.pkl", "rb") as file:
        tfidf = pickle.load(file)

    with open("model/porter_stemmer.pkl", "rb") as file:
        ps = pickle.load(file)

except Exception as e:
    st.error(f"Unable to load model files: {e}")
    st.stop()

# -------------------------------
# 5. Text Preprocessing
# -------------------------------

stop_words = set(stopwords.words("english"))

def transform_text(text):

    text = text.lower()

    words = word_tokenize(text)

    words = [
        re.sub(r"[^a-zA-Z0-9]", "", word)
        for word in words
    ]

    words = [
        ps.stem(word)
        for word in words
        if word and word not in stop_words
    ]

    return " ".join(words)

# -------------------------------
# 6. Application Header
# -------------------------------

st.markdown("""
<div class="main-title">📩 SMS Spam Detector</div>
<div class="subtitle">
    Intelligent message classification using Natural Language Processing
    and Machine Learning.
</div>
""", unsafe_allow_html=True)

# -------------------------------
# 7. Input Section
# -------------------------------


st.markdown("### ✉️ Analyze Your Message")

st.write("Enter your SMS message below to identify whether it is spam or legitimate.")

message = st.text_area(
    "Your Message",
    placeholder="Example: Congratulations! You have won a free iPhone. Claim your prize now!",
    height=150,
    label_visibility="visible"
)



# -------------------------------
# 8. Prediction
# -------------------------------

if st.button("🔍 Analyze Message"):

    if message.strip() == "":
        st.warning("Please enter a message before analyzing.")

    else:

        transformed = transform_text(message)

        vector_input = tfidf.transform([transformed]).toarray()

        prediction = model.predict(vector_input)[0]

        st.markdown("### 📊 Analysis Result")

        if prediction == 1:

            st.markdown("""
            <div class="result-spam">
                <h2>🚨 SPAM MESSAGE</h2>
                <p>This message has been classified as spam.</p>
                <p>Be careful! Avoid clicking suspicious links
                or sharing personal information.</p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-ham">
                <h2>✅ HAM MESSAGE</h2>
                <p>This message has been classified as legitimate.</p>
                <p>No spam indicators were detected by the model.</p>
            </div>
            """, unsafe_allow_html=True)

# -------------------------------
# 9. Footer
# -------------------------------

st.markdown("""
<div class="footer">
    <p>Powered by Python • NLP • TF-IDF • Machine Learning</p>
    <p>SMS Spam Detection Project</p>
</div>
""", unsafe_allow_html=True)
