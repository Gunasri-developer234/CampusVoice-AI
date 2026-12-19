# CampusVoice AI — AI-Based College Feedback Analysis

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Pages
- Dashboard
- Submit Feedback
- Analyze Feedback
- Upload Dataset
- About

## CSV
Your CSV must contain a column named `Feedback`. A `Category` column is optional.

## Project workflow
Data Collection -> Preprocessing -> Feature/Topic Identification -> Sentiment Analysis -> Visualization

## Note
This is an internship/academic demonstration. TextBlob provides a lightweight baseline sentiment analysis; context, sarcasm and mixed sentiment can reduce accuracy.
