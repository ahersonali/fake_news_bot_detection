"""
Model Training Script
Run this script to train models on your own dataset.

Usage:
    python train_models.py --dataset data/news_dataset.csv

Dataset format (CSV):
    title, text, label  (label: 0=real, 1=fake)
"""

import argparse
import pandas as pd
import numpy as np
import os
import sys
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.predictor import FakeNewsPredictor


def train_fake_news_model(csv_path: str):
    """Train fake news detection model"""
    print(f"\n📂 Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)

    required_cols = {'title', 'text', 'label'}
    if not required_cols.issubset(df.columns):
        # Try to infer columns
        if 'content' in df.columns:
            df['text'] = df['content']
        if 'headline' in df.columns:
            df['title'] = df['headline']
        print(f"  Columns available: {list(df.columns)}")

    df = df.dropna(subset=['text', 'label'])
    df['combined'] = df.get('title', '').fillna('') + ' ' + df['text'].fillna('')

    print(f"  ✅ Loaded {len(df)} articles")
    print(f"  Label distribution:\n{df['label'].value_counts()}")

    predictor = FakeNewsPredictor()
    texts = df['combined'].tolist()
    labels = df['label'].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    print(f"\n🔄 Training on {len(X_train)} samples...")
    clean_train = [predictor._preprocess(t) for t in X_train]
    clean_test = [predictor._preprocess(t) for t in X_test]

    X_train_vec = predictor.vectorizer.fit_transform(clean_train)
    X_test_vec = predictor.vectorizer.transform(clean_test)

    predictor.clf.fit(X_train_vec, y_train)

    # Evaluate
    y_pred = predictor.clf.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n📊 Model Performance:")
    print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Real', 'Fake'])}")

    # Save models
    os.makedirs('models', exist_ok=True)
    joblib.dump(predictor.clf, 'models/fake_news_model.pkl')
    joblib.dump(predictor.vectorizer, 'models/tfidf_vectorizer.pkl')
    print(f"\n✅ Models saved to models/")
    return accuracy


def evaluate_on_examples():
    """Quick evaluation using built-in examples"""
    from utils.predictor import FakeNewsPredictor
    predictor = FakeNewsPredictor()

    test_cases = [
        {
            "title": "Scientists Confirm New Vaccine 95% Effective in Phase 3 Trial",
            "text": "Researchers at multiple universities published peer-reviewed findings showing the vaccine reduced infections by 95% across 40,000 participants. The FDA confirmed the results and announced plans for emergency authorization.",
            "expected": "REAL"
        },
        {
            "title": "SHOCKING: Government HIDING alien cure they don't want you to know!!!",
            "text": "You WON'T BELIEVE what mainstream media is suppressing! SHARE before deleted!!! The deep state is concealing this MIRACLE from the public. Wake up sheeple!!!",
            "expected": "FAKE"
        },
        {
            "title": "Central Bank Raises Interest Rates by 0.25%",
            "text": "The Federal Reserve announced a quarter-point interest rate increase, bringing the federal funds rate to 5.25-5.50%. Fed Chair stated that the move aims to bring inflation back to the 2% target while maintaining employment.",
            "expected": "REAL"
        }
    ]

    print("\n🧪 Running built-in evaluation examples:\n")
    correct = 0
    for i, case in enumerate(test_cases, 1):
        result = predictor.predict_news(case['title'], case['text'])
        is_correct = (case['expected'] in result['label'] or
                      (case['expected'] == 'REAL' and 'REAL' in result['label']))
        correct += is_correct
        status = '✅' if is_correct else '❌'
        print(f"{status} Case {i}: Expected={case['expected']} | Got={result['label']} | Confidence={result['confidence']}%")

    print(f"\nScore: {correct}/{len(test_cases)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Fake News Detection Model')
    parser.add_argument('--dataset', type=str, help='Path to CSV dataset')
    parser.add_argument('--evaluate', action='store_true', help='Run evaluation examples')
    args = parser.parse_args()

    if args.evaluate or not args.dataset:
        evaluate_on_examples()
    else:
        train_fake_news_model(args.dataset)
