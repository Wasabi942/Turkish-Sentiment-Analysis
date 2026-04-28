import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle

# Download Turkish stopwords
nltk.download('stopwords')
turkish_stopwords = set(stopwords.words('turkish'))

#  Load the dataset
df = pd.read_csv("yorumlar.csv", sep=";")

# Text cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zçğıöşü\s]', '', text)
    words = text.split()
    clean_words = [word for word in words if word not in turkish_stopwords]
    return " ".join(clean_words)

print("Cleaning data...")
df['Clean_Text'] = df['Metin'].apply(clean_text)

# Define features (X) and target (y)
X = df['Clean_Text'] 
y = df['Durum']

# Train-Test Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# TF-IDF Vectorization
print("Vectorizing text...")
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Model Training
print("Training the model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# Evaluate the Model
predictions = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save Model and Vectorizer for the Web App
with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)
    
with open('sentiment_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model and Vectorizer saved successfully!")