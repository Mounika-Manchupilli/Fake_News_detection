import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ---- PAGE CONFIG (must be first Streamlit command) ----
st.set_page_config(page_title="📰 Fake News Detector", layout="centered")

# ---- Custom CSS for Nude Violet Theme, Button Effects, and Animations ----
st.markdown("""
    <style>
    body, .stApp {
        background-color: #f6f0f8;
        color: #4b3869;
    }
    .main {
        background-color: #f6f0f8 !important;
    }
    .stTextArea textarea {
        background: #f3eafc;
        color: #4b3869;
        border-radius: 14px;
        border: 2px solid #e3d1f7;
        font-size: 1.13rem;
        transition: box-shadow 0.3s, background 0.5s, color 0.5s;
    }
    .stTextArea textarea:focus {
        box-shadow: 0 0 10px #e3d1f7;
        border: 2.5px solid #cbb3e9;
    }
    .stButton>button {
        background: linear-gradient(90deg, #f3eafc 0%, #e3d1f7 100%);
        color: #4b3869;
        border-radius: 28px;
        border: none;
        font-size: 1.13rem;
        padding: 0.7em 2.2em;
        box-shadow: 0 2px 10px #e3d1f7;
        transition: background 0.3s, transform 0.2s, color 0.5s;
        font-weight: 700;
        outline: none;
        animation: fadeInBtn 1s;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #e3d1f7 0%, #f3eafc 100%);
        transform: scale(1.07);
        box-shadow: 0 4px 18px #e3d1f7;
        cursor: pointer;
    }
    @keyframes fadeInBtn {
        from { opacity: 0; transform: scale(0.95);}
        to { opacity: 1; transform: scale(1);}
    }
    .stAlert, .stSuccess, .stError, .stWarning {
        animation: fadeInAlert 1s;
    }
    @keyframes fadeInAlert {
        from { opacity: 0; }
        to { opacity: 1; }
    }
    .title-anim {
        animation: slideDown 1s;
        background: linear-gradient(90deg, #f3eafc 0%, #e3d1f7 100%);
        border-radius: 28px;
        padding: 1.3rem 0.7rem;
        box-shadow: 0 4px 28px #e3d1f7;
        margin-bottom: 1.7rem;
        border: 2.5px solid #e3d1f7;
        font-family: 'Segoe UI', 'Arial', sans-serif;
        letter-spacing: 1.5px;
        color: #4b3869 !important;
        text-align: center;
    }
    @keyframes slideDown {
        from { transform: translateY(-40px); opacity: 0; }
        to { transform: translateY(0); opacity: 1; }
    }
    </style>
""", unsafe_allow_html=True)

# ---- Load and Prepare Data ----
@st.cache_data
def load_data():
    data = pd.read_csv("news.csv")  # make sure news.csv is in project folder
    data["content"] = data["title"] + " " + data["text"]
    return data

data = load_data()

# ---- Split and shuffle data ----
X_train, X_test, y_train, y_test = train_test_split(
    data["content"], data["label"], test_size=0.2, random_state=42, shuffle=True
)

# ---- TF-IDF Vectorizer with improved settings ----
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.8,
    min_df=2,
    ngram_range=(1,2)
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ---- Logistic Regression with class balancing ----
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train_tfidf, y_train)

# ---- Streamlit UI ----
st.markdown('<h1 class="title-anim">📰 Fake News Detection App</h1>', unsafe_allow_html=True)
st.write("Enter a news headline or article below to check if it's **Real** or **Fake**.")

user_input = st.text_area("✏️ Enter News Content Here")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        input_tfidf = vectorizer.transform([user_input])
        prediction = model.predict(input_tfidf)[0]
        if prediction.lower() == "fake":
            st.error("🚨 This news seems **FAKE!**")
        else:
            st.success("✅ This news seems **REAL!**")
