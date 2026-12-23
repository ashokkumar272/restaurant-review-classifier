from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB

from app.text_utils import preprocess_text

root = Path(__file__).resolve().parent
reviews = pd.read_csv(root / "Restaurant_Reviews.tsv", sep="\t", quoting=3)
texts = reviews["Review"].map(preprocess_text)
labels = reviews.iloc[:, -1]
train, test, train_labels, test_labels = train_test_split(
    texts, labels, test_size=0.20, random_state=0
)

vectorizer = TfidfVectorizer(max_features=1500)
classifier = BernoulliNB()
classifier.fit(vectorizer.fit_transform(train), train_labels)
predictions = classifier.predict(vectorizer.transform(test))
print("Held-out accuracy:", accuracy_score(test_labels, predictions))
print("Confusion matrix (rows = actual, columns = predicted, labels = 0, 1)")
print(confusion_matrix(test_labels, predictions, labels=[0, 1]))

# Refit both components on all reviews for the web app after evaluation.
classifier.fit(vectorizer.fit_transform(texts), labels)
joblib.dump(classifier, root / "model.pkl")
joblib.dump(vectorizer, root / "vectorizer.pkl")
