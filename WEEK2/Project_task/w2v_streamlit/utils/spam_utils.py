"""TF-IDF vs Word2Vec pipeline for SMS spam detection."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from .w2v_utils import document_vector


def find_spam_csv(preferred: str | None = None) -> Path:
    candidates = []
    if preferred:
        candidates.append(Path(preferred))
    candidates += [
        Path("data/spam.csv"),
        Path("spam.csv"),
        Path("../data/spam.csv"),
        Path("../spam.csv"),
        Path("/workspaces/NLP/WEEK2/Project_task/w2v_streamlit/data/spam.csv"),
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    for p in Path(".").rglob("spam.csv"):
        if p.is_file():
            return p
    raise FileNotFoundError("spam.csv not found. Put spam.csv in the project root or data/.")


def load_spam(csv_path: str | None = None) -> pd.DataFrame:
    path = find_spam_csv(csv_path)
    df = pd.read_csv(path, encoding="latin-1").dropna(axis=1, how="all")
    label_col = "v1" if "v1" in df.columns else df.columns[0]
    text_col = "v2" if "v2" in df.columns else df.columns[1]
    df = df[[label_col, text_col]].rename(columns={label_col: "label", text_col: "text"})
    df = df.dropna(subset=["text"]).reset_index(drop=True)
    df["label_bin"] = (df["label"].astype(str).str.lower().str.strip() == "spam").astype(int)
    return df


def split_data(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    return train_test_split(
        df["text"].tolist(),
        df["label_bin"].tolist(),
        test_size=test_size,
        stratify=df["label_bin"].tolist(),
        random_state=seed,
    )


def tfidf_features(train_texts, test_texts, max_features: int = 5000):
    vec = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        stop_words="english",
        lowercase=True,
    )
    return vec.fit_transform(train_texts), vec.transform(test_texts), vec


def w2v_features(train_texts, test_texts, kv, vector_size: int):
    X_tr = np.vstack([document_vector(t, kv, vector_size) for t in train_texts])
    X_te = np.vstack([document_vector(t, kv, vector_size) for t in test_texts])
    return X_tr, X_te


def evaluate(clf, X_tr, y_tr, X_te, y_te) -> dict:
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_te)
    return {
        "accuracy": accuracy_score(y_te, preds),
        "precision": precision_score(y_te, preds, zero_division=0),
        "recall": recall_score(y_te, preds, zero_division=0),
        "f1": f1_score(y_te, preds, zero_division=0),
        "report": classification_report(
            y_te, preds, target_names=["ham", "spam"], zero_division=0
        ),
        "confusion": confusion_matrix(y_te, preds),
    }


def run_comparison(train_texts, test_texts, y_train, y_test, kv, vector_size: int) -> dict:
    X_tr_tfidf, X_te_tfidf, _ = tfidf_features(train_texts, test_texts)
    X_tr_w2v, X_te_w2v = w2v_features(train_texts, test_texts, kv, vector_size)

    results = {}
    for clf_name, clf_fn in [
        ("LinearSVC", lambda: LinearSVC()),
        ("LogisticRegression", lambda: LogisticRegression(max_iter=1000)),
    ]:
        results[f"TF-IDF + {clf_name}"] = evaluate(
            clf_fn(), X_tr_tfidf, y_train, X_te_tfidf, y_test
        )
        results[f"Word2Vec + {clf_name}"] = evaluate(
            clf_fn(), X_tr_w2v, y_train, X_te_w2v, y_test
        )
    return results