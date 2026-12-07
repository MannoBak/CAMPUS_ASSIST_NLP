import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from joblib import dump

raw = pd.read_csv("data/Dataset_CAMPUS_ASSIST.csv", dtype=str)
raw = raw.dropna(subset=["question", "type"]).copy()
raw = raw[raw["question"].str.strip().ne("")]
raw = raw[raw["type"].str.strip().ne("")]
X_train, X_test, y_train, y_test = train_test_split(
raw["question"], raw["type"], test_size=0.2,
random_state=42, stratify=raw["type"])
model = Pipeline([
("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
])
model.fit(X_train, y_train)
pred = model.predict(X_test)
print(classification_report(y_test, pred, zero_division=0))
print(confusion_matrix(y_test, pred))
dump(model, "artifacts/classifier.joblib")