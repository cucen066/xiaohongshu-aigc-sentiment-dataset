import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from utils import FIGURE_DIR, MODEL_DIR, PROCESSED_DIR, ensure_dir, jieba_tokenize, load_stopwords

RANDOM_STATE = 42


class JiebaTokenizer:
    """可序列化的 jieba tokenizer 类，用于 TfidfVectorizer"""
    
    def __init__(self, stopwords: set[str]):
        self.stopwords = stopwords
    
    def __call__(self, text: str):
        return jieba_tokenize(text, self.stopwords)


class TextStatFeatures(BaseEstimator, TransformerMixin):
    """Generate simple statistical features from text."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        lengths = np.array([len(text) for text in X], dtype=float)
        excls = np.array([text.count("!") + text.count("！") for text in X], dtype=float)
        questions = np.array([text.count("?") + text.count("？") for text in X], dtype=float)
        features = np.vstack([lengths, excls, questions]).T
        return sparse.csr_matrix(features)


def build_pipeline(stopwords: set[str]) -> Pipeline:
    vectorizer = TfidfVectorizer(
        tokenizer=JiebaTokenizer(stopwords),
        lowercase=False,
        max_features=10000,
        ngram_range=(1, 2),
    )

    features = FeatureUnion(
        [
            ("tfidf", vectorizer),
            ("stats", TextStatFeatures()),
        ]
    )

    classifier = LogisticRegression(
        max_iter=200,
        C=4.0,
        class_weight="balanced",
        n_jobs=-1,
        solver="liblinear",
    )

    return Pipeline([
        ("features", features),
        ("classifier", classifier),
    ])


def plot_confusion_matrix(y_true, y_pred, output_path: Path) -> None:
    ensure_dir(output_path.parent)
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix")
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def plot_roc_curve(y_true, prob, output_path: Path) -> None:
    ensure_dir(output_path.parent)
    fpr, tpr, _ = roc_curve(y_true, prob)
    plt.plot(fpr, tpr, label="ROC")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def train(
    data_path: Path = PROCESSED_DIR / "processed_comments.csv",
    model_path: Path = MODEL_DIR / "baseline_lr.pkl",
    metrics_path: Path = PROCESSED_DIR / "metrics.json",
) -> dict:
    data = pd.read_csv(data_path)
    if "text" not in data.columns or "sentiment_label" not in data.columns:
        raise ValueError("Processed data must contain 'text' and 'sentiment_label' columns")

    X = data["text"].astype(str)
    y = data["sentiment_label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    stopwords = load_stopwords()
    pipeline = build_pipeline(stopwords)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)[:, 1]

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )

    try:
        auc = roc_auc_score(y_test, proba)
    except ValueError:
        auc = None

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "auc": float(auc) if auc is not None else None,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "class_report": classification_report(y_test, y_pred, output_dict=True),
    }

    ensure_dir(model_path.parent)
    joblib.dump(pipeline, model_path)

    ensure_dir(metrics_path.parent)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    predictions = pd.DataFrame(
        {
            "text": X_test,
            "true_label": y_test,
            "pred_label": y_pred,
            "positive_prob": proba,
        }
    )
    pred_path = metrics_path.parent / "test_predictions.csv"
    predictions.to_csv(pred_path, index=False, encoding="utf-8")

    plot_confusion_matrix(y_test, y_pred, FIGURE_DIR / "confusion_matrix.png")
    if auc is not None:
        plot_roc_curve(y_test, proba, FIGURE_DIR / "roc_curve.png")

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train baseline TF-IDF + LR model")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=PROCESSED_DIR / "processed_comments.csv",
        help="Processed CSV path",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=MODEL_DIR / "baseline_lr.pkl",
        help="Where to save the trained model",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=PROCESSED_DIR / "metrics.json",
        help="Where to save metrics JSON",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = train(args.data_path, args.model_path, args.metrics_path)
    print(json.dumps(results, ensure_ascii=False, indent=2))
