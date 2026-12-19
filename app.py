import streamlit as st
import pandas as pd
import re
from textblob import TextBlob

st.set_page_config(page_title="CampusVoice AI", page_icon="🎓", layout="wide")

# ---------- Styling ----------
st.markdown("""
<style>
.block-container {padding-top: 1.5rem; max-width: 1200px;}
.hero {padding: 22px 26px; border-radius: 18px; background: linear-gradient(135deg,#e8f0ff,#f8fbff); margin-bottom: 20px;}
.small {color:#667085;font-size:14px;}
</style>
""", unsafe_allow_html=True)

# ---------- Data / helpers ----------
TOPICS = {
    "Faculty": ["faculty", "teacher", "teaching", "professor", "lecturer", "staff"],
    "Academics": ["course", "subject", "syllabus", "academic", "class", "exam", "practical"],
    "Infrastructure": ["lab", "laboratory", "classroom", "building", "campus", "equipment", "facility", "facilities"],
    "Library": ["library", "book", "books", "reading"],
    "Placement": ["placement", "job", "career", "interview", "company", "training"],
    "Student Support": ["support", "counselling", "counseling", "student service", "guidance"],
    "Activities": ["event", "club", "sports", "activity", "activities", "cultural"],
}

POSITIVE = ["excellent", "good", "great", "helpful", "supportive", "clear", "useful", "comfortable", "friendly", "best", "satisfied", "improve", "improved"]
NEGATIVE = ["bad", "poor", "worst", "difficult", "insufficient", "lack", "problem", "problems", "issue", "issues", "improve", "need", "needs", "unclear"]

def preprocess(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def analyze_sentiment(text):
    clean = preprocess(text)
    score = TextBlob(clean).sentiment.polarity
    if score > 0.10:
        label = "Positive"
    elif score < -0.10:
        label = "Negative"
    else:
        label = "Neutral"
    return label, round(score, 3)

def detect_topics(text):
    clean = preprocess(text)
    found = []
    for topic_name, words in TOPICS.items():
        if any(re.search(r"\b" + re.escape(w) + r"\b", clean) for w in words):
            found.append(topic_name)
    return ", ".join(found) if found else "General"

def analyze_df(df):
    out = df.copy()
    out = out.dropna(subset=["Feedback"])
    out["Feedback"] = out["Feedback"].astype(str)
    results = out["Feedback"].apply(analyze_sentiment)
    out["Sentiment"] = results.apply(lambda x: x[0])
    out["Polarity"] = results.apply(lambda x: x[1])
    out["Topic"] = out["Feedback"].apply(detect_topics)
    out["Processed_Text"] = out["Feedback"].apply(preprocess)
    return out

# ---------- Sidebar ----------
st.sidebar.title("🎓 CampusVoice AI")
st.sidebar.caption("College Feedback Intelligence")
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Submit Feedback", "Analyze Feedback", "Upload Dataset", "About"]
)
st.sidebar.divider()
st.sidebar.info("Demo application for internship project presentation.")

# ---------- Header ----------
st.markdown("""
<div class="hero">
<h1>🎓 CampusVoice AI</h1>
<p>AI-Based College Feedback Analysis</p>
<span class="small">Turn student feedback into organized, actionable insights.</span>
</div>
""", unsafe_allow_html=True)

# ---------- Session data ----------
if "feedback_data" not in st.session_state:
    st.session_state.feedback_data = pd.DataFrame(columns=["Feedback", "Category", "Sentiment", "Polarity", "Topic"])

# ---------- Dashboard ----------
if page == "Dashboard":
    st.subheader("📊 Feedback Dashboard")

    df = st.session_state.feedback_data
    if df.empty:
        st.warning("No feedback has been added yet. Use 'Submit Feedback' or upload a CSV.")
        st.markdown("### What this project analyzes")
        c1, c2, c3 = st.columns(3)
        c1.info("📝 **Text feedback**\n\nStudent comments are cleaned before analysis.")
        c2.info("😊 **Sentiment**\n\nComments are grouped as positive, neutral or negative.")
        c3.info("🏷️ **Topics**\n\nCommon areas such as faculty, academics and infrastructure are identified.")
    else:
        total = len(df)
        pos = int((df["Sentiment"] == "Positive").sum())
        neu = int((df["Sentiment"] == "Neutral").sum())
        neg = int((df["Sentiment"] == "Negative").sum())

        a,b,c,d = st.columns(4)
        a.metric("Total Feedback", total)
        b.metric("Positive", pos)
        c.metric("Neutral", neu)
        d.metric("Negative", neg)

        st.divider()
        left, right = st.columns(2)
        with left:
            st.markdown("#### Sentiment Distribution")
            st.bar_chart(df["Sentiment"].value_counts())
        with right:
            st.markdown("#### Topic Distribution")
            topic_counts = df["Topic"].str.split(", ").explode().value_counts()
            st.bar_chart(topic_counts)

        st.markdown("#### Recent Feedback")
        st.dataframe(df[["Feedback", "Category", "Sentiment", "Topic", "Polarity"]].tail(10),
                     use_container_width=True)

# ---------- Submit ----------
elif page == "Submit Feedback":
    st.subheader("📝 Student Feedback Form")
    st.caption("This demo stores feedback only for the current application session.")

    with st.form("feedback_form"):
        category = st.selectbox(
            "Feedback category",
            ["Faculty", "Academics", "Infrastructure", "Library", "Placement", "Student Support", "Activities", "General"]
        )
        feedback = st.text_area(
            "Your feedback",
            placeholder="Example: The faculty are supportive, but laboratory equipment needs improvement."
        )
        submitted = st.form_submit_button("Submit & Analyze", type="primary")

    if submitted:
        if not feedback.strip():
            st.error("Please enter feedback.")
        else:
            label, score = analyze_sentiment(feedback)
            detected = detect_topics(feedback)
            row = pd.DataFrame([{
                "Feedback": feedback,
                "Category": category,
                "Sentiment": label,
                "Polarity": score,
                "Topic": detected
            }])
            st.session_state.feedback_data = pd.concat(
                [st.session_state.feedback_data, row], ignore_index=True
            )
            st.success("Feedback analyzed successfully.")
            x,y,z = st.columns(3)
            x.metric("Sentiment", label)
            y.metric("Polarity", score)
            z.metric("Detected Topic", detected)

# ---------- Single analysis ----------
elif page == "Analyze Feedback":
    st.subheader("🤖 Analyze Individual Feedback")
    text = st.text_area("Enter a feedback comment", height=140)

    if st.button("Run AI Analysis", type="primary"):
        if not text.strip():
            st.warning("Enter feedback first.")
        else:
            label, score = analyze_sentiment(text)
            detected = detect_topics(text)
            st.markdown("### Analysis Result")
            a,b,c = st.columns(3)
            a.metric("Sentiment", label)
            b.metric("Polarity Score", score)
            c.metric("Topic", detected)
            st.markdown("#### Preprocessed Text")
            st.code(preprocess(text))
            st.caption("Automated sentiment analysis can miss sarcasm, context and mixed opinions; human review remains important.")

# ---------- Dataset ----------
elif page == "Upload Dataset":
    st.subheader("📂 Batch Dataset Analysis")
    st.write("Upload a CSV file containing a column named `Feedback`.")
    uploaded = st.file_uploader("Choose CSV", type=["csv"])

    if uploaded:
        raw = pd.read_csv(uploaded)
        if "Feedback" not in raw.columns:
            st.error("The CSV must contain a column named 'Feedback'.")
        else:
            result = analyze_df(raw)
            st.session_state.feedback_data = result[["Feedback", "Category"]].assign(
                Sentiment=result["Sentiment"], Polarity=result["Polarity"], Topic=result["Topic"]
            )
            st.success(f"Analyzed {len(result)} feedback responses.")
            st.dataframe(st.session_state.feedback_data, use_container_width=True)
            st.download_button(
                "⬇️ Download Analysis CSV",
                st.session_state.feedback_data.to_csv(index=False).encode("utf-8"),
                "feedback_analysis.csv",
                "text/csv"
            )

# ---------- About ----------
else:
    st.subheader("ℹ️ About the Project")
    st.markdown("""
### Objective
The objective is to analyze student feedback and identify sentiment and recurring areas
such as teaching, academics, infrastructure, library and placements.

### Project workflow
**Data Collection → Preprocessing → Feature/Topic Identification → Sentiment Analysis → Visualization**

### Technologies
- Python
- Pandas
- TextBlob
- Streamlit
- Regular Expressions

### Important note
This version uses TextBlob for a lightweight baseline sentiment model. It is intended for
academic demonstration and should not be treated as a definitive judgment of student or
faculty performance.
""")
