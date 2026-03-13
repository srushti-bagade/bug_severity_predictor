import streamlit as st
import pickle
import re
import pandas as pd
import matplotlib.pyplot as plt

# Load model

model = pickle.load(open("bug_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Page configuration

st.set_page_config(
page_title="AI Bug Severity Predictor",
page_icon="🐞",
layout="centered"
)

# Sidebar

st.sidebar.title("📊 Project Info")
st.sidebar.write("""
AI Bug Severity Predictor

Dataset: 113K GitHub bug reports
Model: Logistic Regression + TF-IDF
Accuracy: ~77%

Built with:
• Streamlit
• Scikit-learn
• Python
""")

# Custom CSS styling

st.markdown("""

<style>

.big-title {
    font-size:42px;
    font-weight:bold;
    text-align:center;
    color:#4CAF50;
}

.subtitle {
    text-align:center;
    color:gray;
}

.stButton>button {
    background-color:#4CAF50;
    color:white;
    font-size:18px;
    height:55px;
    border-radius:10px;
}

textarea {
    border-radius:10px;
}

.report-card {
    background-color:#1c1f26;
    padding:25px;
    border-radius:15px;
    border:1px solid #333;
    margin-top:20px;
}

</style>

""", unsafe_allow_html=True)

# Title

st.markdown('<div class="big-title">🐞 AI Bug Severity Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Predict software bug severity using Machine Learning</div>', unsafe_allow_html=True)

st.write("")

# Example bug buttons

st.subheader("Try Example Bugs")

col1, col2, col3 = st.columns(3)

if "example_bug" not in st.session_state:
  st.session_state.example_bug = ""

with col1:
 if st.button("💥 Crash Bug"):
  st.session_state.example_bug = "Application crashes when uploading large file"

with col2:
  if st.button("🐢 Performance Bug"):
   st.session_state.example_bug = "Page takes more than 10 seconds to load"

with col3:
  if st.button("📱 UI Bug"):
   st.session_state.example_bug = "Login button not aligned properly on mobile screen"

# Input box

bug_text = st.text_area(
"Enter bug description",
value=st.session_state.example_bug,
height=150,
placeholder="Example: Application crashes when uploading large file..."
)

# Text cleaning

def clean_text(text):
  text = str(text).lower()
  text = re.sub(r"http\S+", "", text)
  text = re.sub(r"[^a-zA-Z ]", "", text)
  return text

# Prediction function

def predict_bug(text):
  text = clean_text(text)
  vec = vectorizer.transform([text])
  prediction = model.predict(vec)[0]
  probs = model.predict_proba(vec)[0]
  return prediction, probs, vec

# Risk score calculation

def calculate_risk_score(probs):
  score = (
  probs[0] * 100 +
  probs[1] * 60 +
  probs[2] * 20
)
  return round(score, 2)

# AI recommendation generator

def generate_recommendation(severity, keywords):
   suggestions = []

   for word in keywords:

      if "crash" in word or "fail" in word or "error" in word:
        suggestions.append("Check system logs and stack traces for crash details.")

      elif "upload" in word or "file" in word:
        suggestions.append("Validate file size limits and inspect file handling logic.")

      elif "memory" in word:
        suggestions.append("Check memory allocation and possible memory leaks.")

      elif "login" in word or "auth" in word:
        suggestions.append("Review authentication logic and session management.")

      elif "database" in word or "query" in word:
        suggestions.append("Inspect database queries and indexing performance.")

      elif "slow" in word or "performance" in word:
        suggestions.append("Profile application performance and optimize heavy operations.")

      elif "ui" in word or "button" in word or "layout" in word:
        suggestions.append("Check UI styling and responsive layout for alignment issues.")

   if severity == "Critical":
    suggestions.append("Investigate recent commits that may have introduced the issue.")

   if len(suggestions) == 0:
    suggestions.append("Reproduce the bug locally and inspect the related module.")

   return list(set(suggestions))


# Prediction button

if st.button("🚀 Predict Severity"):

  if bug_text.strip() == "":
    st.warning("Please enter a bug description.")

  else:

    result, probs, vec = predict_bug(bug_text)

    # Extract keywords
    feature_names = vectorizer.get_feature_names_out()
    word_scores = vec.toarray()[0]
    top_indices = word_scores.argsort()[-10:]
    important_words = [feature_names[i] for i in top_indices if word_scores[i] > 0]

    # Risk score
    risk_score = calculate_risk_score(probs)

    # Report card container
    st.markdown('<div class="report-card">', unsafe_allow_html=True)

    # Severity
    st.subheader("Severity Level")

    if result == "Critical":
        st.error(f"🚨 {result}")
    elif result == "Major":
        st.warning(f"⚠ {result}")
    else:
        st.success(f"✅ {result}")

    # Risk Score
    st.subheader("Bug Risk Score")

    st.metric(
        label="Risk Score",
        value=f"{risk_score}/100"
    )

    st.progress(int(risk_score))

    # Prediction confidence chart
    st.subheader("Prediction Confidence")

    labels = ["Critical", "Major", "Minor"]

    df = pd.DataFrame({
        "Severity": labels,
        "Probability": probs
    })

    fig, ax = plt.subplots()
    ax.bar(df["Severity"], df["Probability"])
    ax.set_ylabel("Probability")
    ax.set_title("Model Confidence")

    st.pyplot(fig)

    # Important words
    st.subheader("Important Keywords Detected")

    if important_words:
        st.write(", ".join(important_words))
    else:
        st.write("No significant keywords detected.")

    # AI suggestions
    st.subheader("AI Suggested Fix")

    suggestions = generate_recommendation(result, important_words)

    for s in suggestions:
        st.write("•", s)

    st.markdown('</div>', unsafe_allow_html=True)
#Footer

st.write("")
st.markdown("---")
st.caption("Built with Machine Learning using Streamlit")