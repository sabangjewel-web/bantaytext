"""Local ML model: TF-IDF + Logistic Regression.

Trained on the synthetic messages (data/training_messages.csv) plus the real
Philippine messages collected by the team (data/real_messages.csv).
"""
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SYNTHETIC_PATH = DATA_DIR / "training_messages.csv"
REAL_PATH = DATA_DIR / "real_messages.csv"
SAFE_LABEL = "Safe"


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("features", FeatureUnion([
            # char n-grams handle Taglish/Bisaya spelling variations and typos
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                     lowercase=True, sublinear_tf=True)),
            # word n-grams catch key phrases such as "i-verify", "click", "claim"
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                                     lowercase=True, sublinear_tf=True,
                                     token_pattern=r"(?u)\b\w+\b")),
        ])),
        ("clf", LogisticRegression(max_iter=2000, C=10, class_weight="balanced")),
    ])


def load_training_data() -> pd.DataFrame:
    frames = [pd.read_csv(SYNTHETIC_PATH)[["message", "label"]]]
    if REAL_PATH.exists():
        frames.append(pd.read_csv(REAL_PATH)[["message", "label"]])
    return pd.concat(frames, ignore_index=True)


def train_model() -> Pipeline:
    df = load_training_data()
    model = build_pipeline()
    model.fit(df["message"], df["label"])
    return model


def predict(model: Pipeline, text: str) -> dict:
    """Return the predicted category and the probability that the text is a scam."""
    probs = model.predict_proba([text])[0]
    classes = list(model.classes_)
    best = classes[int(probs.argmax())]
    p_safe = float(probs[classes.index(SAFE_LABEL)])
    return {
        "category": best,
        "scam_probability": round((1 - p_safe) * 100),
        "confidence": round(float(probs.max()) * 100),
    }
