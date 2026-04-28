import streamlit as st
import pickle
import re

# LOAD MODEL AND VECTORIZER 
@st.cache_resource
def load_models():
    with open('vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    with open('sentiment_model.pkl', 'rb') as f:
        model = pickle.load(f)
    return vectorizer, model

vectorizer, model = load_models()

# TEXT CLEANING FUNCTION 
def clean_text(text):
    text = str(text).lower()
    # Keep only Turkish characters and spaces
    text = re.sub(r'[^a-zçğıöşü\s]', '', text)
    return text

# WEB INTERFACE DESIGN 
st.set_page_config(page_title="Sentiment Analysis", page_icon="🛍️")
st.title("🛍️ Turkish E-Commerce Sentiment Analysis")
st.markdown("This application uses NLP to classify Turkish customer reviews as **Positive**, **Negative**, or **Neutral**.")
st.divider() 

user_review = st.text_area("Please enter a Turkish product review to analyze:", height=150)

if st.button("Analyze Review", type="primary"):
    if user_review.strip() == "":
        st.warning("⚠️ Please enter some text to analyze.")
    else:
        with st.spinner('Analyzing sentiment...'):
            # Clean and vectorize the text
            cleaned_review = clean_text(user_review)
            review_vector = vectorizer.transform([cleaned_review])
            
            # Predict probabilities
            probabilities = model.predict_proba(review_vector)[0]
            negative_prob = probabilities[0]
            positive_prob = probabilities[1]
            
            # Display Results
            st.subheader("🎯 Analysis Result:")
            
            if positive_prob > 0.65:
                st.success(f"🟢 This review is classified as **POSITIVE**! (Confidence: {positive_prob*100:.1f}%)")
            elif negative_prob > 0.65:
                st.error(f"🔴 This review is classified as **NEGATIVE**! (Confidence: {negative_prob*100:.1f}%)")
            else:
                st.info("⚪ This review is classified as **NEUTRAL**. (No strong sentiment detected)")