# 🛍️ Turkish E-Commerce Sentiment Analysis

This project is a Machine Learning application that analyzes Turkish customer reviews from e-commerce platforms using Natural Language Processing (NLP) techniques. It instantly classifies reviews into **Positive**, **Negative**, or **Neutral** categories.

## 🚀 Project Overview
The main goal of this project is to automate the analysis of customer feedback using ML algorithms, providing instant insights into product and service quality. The model achieves an accuracy of **88.56%** on test data.

## 🛠️ Tech Stack & Libraries
* **Python** (Core language)
* **Pandas & NumPy** (Data manipulation and preprocessing)
* **NLTK (Natural Language Toolkit)** (Text cleaning, Turkish stop-words filtering)
* **Scikit-Learn** (TF-IDF Vectorization, Logistic Regression)
* **Streamlit** (Interactive web application interface)

## 📂 Repository Structure
* `model_egitimi.py`: The core script for data preprocessing, NLP cleaning steps, and model training.
* `app.py`: The Streamlit web application that utilizes the trained model for real-time inference.
* `requirements.txt`: List of project dependencies.
* `vectorizer.pkl` & `sentiment_model.pkl`: Exported model files (TF-IDF vocabulary and Logistic Regression weights).

## 💻 How to Run Locally

To run this application on your local machine, follow these steps:

1. Clone the repository.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt


*Developer*: Sudenur Er