import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib

# Load dataset
data = pd.read_csv("dataset/names_dataset.csv")

# Features and Labels
X = data["name"]
y = data["gender"]

# Convert text into numerical features
vectorizer = CountVectorizer(analyzer='char')

X_vectorized = vectorizer.fit_transform(X)

# Train Model
model = MultinomialNB()
model.fit(X_vectorized, y)

# Save model and vectorizer
joblib.dump(model, "gender_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model trained successfully!")