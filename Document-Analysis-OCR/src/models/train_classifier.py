"""Train a simple TF-IDF + LogisticRegression classifier on labeled OCR text data."""
import argparse
import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report
import joblib

def load_data(csv_path):
    # Expect CSV with columns: 'text', 'label'
    return pd.read_csv(csv_path)

def train(csv_path, model_out):
    df = load_data(csv_path)
    X = df['text'].fillna('')
    y = df['label']
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipeline = make_pipeline(
        TfidfVectorizer(max_features=20000, ngram_range=(1,2)),
        LogisticRegression(max_iter=1000)
    )
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_val)
    print(classification_report(y_val, preds))
    joblib.dump(pipeline, model_out)
    print(f"Saved model to {model_out}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True, help='Labeled CSV file with text and label columns')
    parser.add_argument('--out', default='models/classifier.joblib', help='Output model path')
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    train(args.csv, args.out)