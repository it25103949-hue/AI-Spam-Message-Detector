import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

import joblib


# Load Dataset
data = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)


# Convert labels into numbers
data["label"] = data["label"].map({
    "ham": 0,
    "spam": 1
})


# Split dataset
X = data["message"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Create Machine Learning Model
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("classifier", MultinomialNB())
])


# Train Model
model.fit(X_train, y_train)


# Test Model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model Training Completed!")
print("Accuracy:", accuracy)

print(classification_report(
    y_test,
    predictions,
    target_names=["Not Spam", "Spam"]
))


# Save Model
joblib.dump(model, "spam_model.pkl")

print("Model saved successfully!")