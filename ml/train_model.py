import os
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_PATH = os.path.join(BASE_DIR, "ml", "cyberbullying_model.pkl")

all_dfs = []

for file in os.listdir(DATASET_DIR):
    if file.endswith(".csv"):
        path = os.path.join(DATASET_DIR, file)
        df = pd.read_csv(path, encoding="latin1")

        # Normalize column names
        df.columns = df.columns.str.lower()

        if {"text", "oh_label"}.issubset(df.columns):
            df = df[["text", "oh_label"]]
            df.dropna(inplace=True)
            all_dfs.append(df)
            print(f"Loaded {file} ({len(df)} rows)")
        else:
            print(f"Skipped {file}: required columns not found")

# Combine all datasets
df = pd.concat(all_dfs, ignore_index=True)

print(f"\nTotal training samples: {len(df)}")

X = df["text"]
y = df["oh_label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=12000
    )),
    ("clf", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
print("\nModel Evaluation Report:\n")
print(classification_report(y_test, y_pred))

with open(MODEL_PATH, "wb") as f:
    pickle.dump(pipeline, f)

print("\nModel trained on ALL CSV files and saved successfully.")