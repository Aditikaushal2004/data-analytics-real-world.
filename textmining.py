"""Text mining: turn text into numbers (TF-IDF), classify it, and show the words that matter."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_DIR = Path(__file__).parent / "data"

# Leftovers from "&gt;", "&lt;", "&amp;" and from splitting words like "I'll" and "don't".
STOP = list(ENGLISH_STOP_WORDS | {"gt", "lt", "amp", "ll", "ve", "don", "didn", "doesn", "isn", "wasn", "won"})

TEXT_SETS = {
    "SMS messages: spam or not (5,574 real texts)": dict(
        file="sms.tsv", names=["label", "text"], labels=None),
    "Movie review sentences: positive or negative (6,919)": dict(
        file="sst2.tsv", names=["text", "label"], labels={1: "positive", 0: "negative"}),
}


def load_text_set(name: str) -> pd.DataFrame:
    cfg = TEXT_SETS[name]
    df = pd.read_csv(DATA_DIR / cfg["file"], sep="\t", header=None, names=cfg["names"],
                     quoting=3, on_bad_lines="skip", dtype=str).dropna()
    if cfg["labels"]:
        df["label"] = df["label"].astype(int).map(cfg["labels"])
    return df[["text", "label"]].reset_index(drop=True)


def train_text_model(texts, labels, model="Logistic Regression", test_size=0.25, seed=42) -> dict:
    texts, labels = pd.Series(list(texts)).astype(str), pd.Series(list(labels)).astype(str)
    Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=test_size, random_state=seed,
                                          stratify=labels if labels.value_counts().min() >= 2 else None)
    clf = LogisticRegression(max_iter=1000) if model == "Logistic Regression" else MultinomialNB()
    pipe = Pipeline([("tfidf", TfidfVectorizer(stop_words=STOP, ngram_range=(1, 2),
                                               min_df=2, max_features=30000, sublinear_tf=True)),
                     ("clf", clf)]).fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    classes = list(pipe.classes_)
    avg, kw = ("binary", {"pos_label": classes[1]}) if len(classes) == 2 else ("weighted", {})
    words = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    top = {}
    c = pipe.named_steps["clf"]
    if len(classes) == 2:
        score = c.coef_[0] if hasattr(c, "coef_") else c.feature_log_prob_[1] - c.feature_log_prob_[0]
        order = np.argsort(score)
        top[classes[0]] = list(words[order[:15]])
        top[classes[1]] = list(words[order[::-1][:15]])
    else:
        for i, cl in enumerate(classes):
            sc = c.coef_[i] if hasattr(c, "coef_") else c.feature_log_prob_[i]
            top[cl] = list(words[np.argsort(sc)[::-1][:15]])
    return {"pipeline": pipe, "classes": classes, "top_words": top,
            "accuracy": accuracy_score(yte, pred),
            "precision": precision_score(yte, pred, average=avg, zero_division=0, **kw),
            "recall": recall_score(yte, pred, average=avg, zero_division=0, **kw),
            "f1": f1_score(yte, pred, average=avg, zero_division=0, **kw),
            "baseline": float(yte.value_counts(normalize=True).max()),
            "confusion": pd.DataFrame(confusion_matrix(yte, pred, labels=classes),
                                      index=[f"actual {c}" for c in classes],
                                      columns=[f"predicted {c}" for c in classes]),
            "n_train": len(Xtr), "n_test": len(Xte)}


def word_counts(texts, n=20) -> pd.DataFrame:
    cv = CountVectorizer(stop_words=STOP, min_df=2)
    X = cv.fit_transform(pd.Series(list(texts)).astype(str))
    counts = np.asarray(X.sum(axis=0)).ravel()
    out = pd.DataFrame({"word": cv.get_feature_names_out(), "count": counts})
    return out.sort_values("count", ascending=False).head(n).reset_index(drop=True)
