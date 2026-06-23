import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# PAGE SETTINGS
# -----------------------------
st.set_page_config(
    page_title="AI FAQ Assistant",
    page_icon="🤖",
    layout="centered"
)

# -----------------------------
# CUSTOM CSS
# -----------------------------
st.markdown("""
<style>
.stApp {
    background-color: #0F172A;
}

.title {
    text-align: center;
    color: #38BDF8;
    font-size: 40px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: white;
    margin-bottom: 20px;
}

.user-box {
    background-color: #334155;
    color: white;
    padding: 10px;
    border-radius: 10px;
    margin-top: 10px;
}

.bot-box {
    background-color: #1E293B;
    color: white;
    padding: 10px;
    border-radius: 10px;
    margin-top: 5px;
    border-left: 4px solid #38BDF8;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# HEADER
# -----------------------------
st.markdown(
    "<div class='title'>🤖 AI FAQ Assistant</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Ask questions and get instant answers</div>",
    unsafe_allow_html=True
)

# -----------------------------
# LOAD FAQ DATA
# -----------------------------
df = pd.read_csv("faq_data.csv")

questions = df["Question"]
answers = df["Answer"]

# -----------------------------
# SIMPLE PREPROCESSING
# -----------------------------
def preprocess(text):
    return text.lower().strip()

processed_questions = [preprocess(q) for q in questions]

# -----------------------------
# TF-IDF MODEL
# -----------------------------
vectorizer = TfidfVectorizer()

faq_vectors = vectorizer.fit_transform(
    processed_questions
)

# -----------------------------
# CHAT HISTORY
# -----------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# -----------------------------
# USER INPUT
# -----------------------------
user_question = st.text_input(
    "Enter your question:"
)

# -----------------------------
# ASK BUTTON
# -----------------------------
if st.button("Ask"):

    if user_question:

        processed_input = preprocess(
            user_question
        )

        user_vector = vectorizer.transform(
            [processed_input]
        )

        similarity = cosine_similarity(
            user_vector,
            faq_vectors
        )

        best_match = similarity.argmax()

        confidence = similarity.max()

        if confidence < 0.25:
            answer = "Sorry, I couldn't find a matching answer."
        else:
            answer = answers.iloc[best_match]

        st.session_state.history.append(
            (user_question, answer, confidence)
        )

# -----------------------------
# DISPLAY CHAT HISTORY
# -----------------------------
for q, a, c in reversed(
    st.session_state.history
):

    st.markdown(
        f"<div class='user-box'>👤 {q}</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        f"<div class='bot-box'>🤖 {a}<br><br>Confidence: {c:.2f}</div>",
        unsafe_allow_html=True
    )

# -----------------------------
# CLEAR CHAT
# -----------------------------
if st.button("Clear Chat"):
    st.session_state.history = []
    st.rerun()