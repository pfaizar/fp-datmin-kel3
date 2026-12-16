"""Turns text into predictions. No Streamlit in here, so the notebook export can use the same code to check the saved models."""
import re
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ART = Path(__file__).parent / "artifacts"

# the same cleaning as the notebook (section 2): lower case, then remove these patterns
REMOVE = [
    r"https?://\S+|www\.\S+",                                  # links
    r"[@#]\w+",                                                # mentions and hashtags
    r"ikuti berita terkini dari tempo.*?sini|baca juga",       # news boilerplate
    r"\(?\b[a-z]{3}(?:/[a-z]{3})+\)",                          # reporter initials, e.g. (dhf/fra)
    r"\b(?:cnn indonesia|cnnindonesia|kompas|tempo|turnbackhoax|mafindo)(?:\.com|\.co|\.id)?\b",  # media names
    r"\b(?:salah|hoax|hoaks|penjelasan|referensi|faktanya|narasi|kategori|periksa fakta|cek fakta|penelusuran|ditelusuri)\b",
    r"[^a-z\s]",                                               # digits and punctuation
]
EMBEDDERS = {  # name: (model on Hugging Face, text put in front of every input)
    "e5": ("intfloat/multilingual-e5-base", "query: "),
    "indobert": ("indobenchmark/indobert-base-p1", ""),
}


def clean_text(text):
    text = str(text).lower()
    for pattern in REMOVE:
        text = re.sub(pattern, " ", text)
    return " ".join(text.split())


# ---------- features ----------
@lru_cache(maxsize=2)
def _load_embedder(name):
    import torch
    from transformers import AutoModel, AutoTokenizer

    model_name = EMBEDDERS[name][0]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:  # use the saved copy when there is one (no internet needed)
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModel.from_pretrained(model_name, local_files_only=True)
    except OSError:
        tokenizer, model = AutoTokenizer.from_pretrained(model_name), AutoModel.from_pretrained(model_name)
    return tokenizer, model.to(device).eval(), device


def embed_texts(texts, name, batch_size=16):
    """One vector per text: the average of its token vectors, scaled to length 1. Same as the notebook (cut at 512 tokens)."""
    import torch

    tokenizer, model, device = _load_embedder(name)
    prefix = EMBEDDERS[name][1]
    vectors = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        tokens = tokenizer([prefix + t for t in batch], padding=True, truncation=True,
                           max_length=512, return_tensors="pt").to(device)
        with torch.inference_mode():
            hidden = model(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1)
        average = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
        vectors[start:start + len(batch)] = torch.nn.functional.normalize(average, dim=1).cpu().numpy()
    return vectors


@lru_cache(maxsize=1)
def _tfidf_and_lsa():
    return joblib.load(ART / "tfidf.joblib"), joblib.load(ART / "lsa.joblib")


def features_for(name, cleaned, cache=None):
    """Feature matrix of the cleaned texts. `cache` lets several models share one embedding."""
    cache = {} if cache is None else cache
    if name not in cache:
        if name in EMBEDDERS:
            cache[name] = embed_texts(list(cleaned), name)
        else:
            vectorizer, lsa = _tfidf_and_lsa()
            matrix = vectorizer.transform(cleaned)
            cache[name] = lsa.transform(matrix) if name == "lsa" else matrix
    return cache[name]


# ---------- models ----------
@lru_cache(maxsize=None)
def load_registry():
    return pd.read_csv(ART / "registry.csv")


@lru_cache(maxsize=12)
def load_bundle(file):
    return joblib.load(ART / "models" / file)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def run_bundle(bundle, X):
    """Predictions of one saved model on a feature matrix.
    Hoax: p = chance of hoax (a real probability, or calibrated from the SVM margin), p_cut = the model's own cut-off in the same scale.
    Topic: proba = one probability per topic."""
    model = bundle["model_obj"]
    if bundle["task"] == "topic":
        proba = model.predict_proba(X)
        return {"label": np.asarray(model.classes_)[proba.argmax(axis=1)], "proba": proba}
    if bundle["calib"] is None:  # the model gives probabilities
        score = model.predict_proba(X)[:, 1]
        p = score
    else:  # SVM: margin first, then turned into a chance with a curve fitted on cross-validation scores
        score = model.decision_function(X)
        slope, shift = bundle["calib"]
        p = sigmoid(slope * score + shift)
    return {"label": (score > bundle["cut"]).astype(int), "score": score, "p": p, "p_cut": bundle["p_cut"]}


def predict_texts(file, cleaned, cache=None):
    """Load one saved model and predict a list of cleaned texts."""
    bundle = load_bundle(file)
    return run_bundle(bundle, features_for(bundle["features"], cleaned, cache))


def explain(file, cleaned_text, class_index=1, top=8):
    """Words that moved a linear TF-IDF model most (positive = towards hoax, or towards the topic). None for other models."""
    bundle = load_bundle(file)
    model = bundle["model_obj"]
    if bundle["features"] != "tfidf" or not hasattr(model, "coef_"):
        return None
    vectorizer, _ = _tfidf_and_lsa()
    row = vectorizer.transform([cleaned_text]).tocoo()
    if row.nnz == 0:
        return None
    coef = model.coef_[0] if model.coef_.shape[0] == 1 else model.coef_[class_index]
    words = vectorizer.get_feature_names_out()[row.col]
    table = pd.DataFrame({"word": words, "effect": row.data * coef[row.col]}).sort_values("effect")
    return pd.concat([table.head(top), table.tail(top)]).drop_duplicates("word")


# ---------- examples ----------
_INDONESIAN = set("yang dan di ini itu dengan untuk dari pada tidak adalah akan dalam juga ke ada oleh saya kami".split())


def good_examples(frame):
    """Test texts that look good as examples: medium or long, readable Indonesian, no links, not shouting.
    Hoax claims are shorter than news articles, so they need fewer words."""
    text = frame["text"]
    words = text.str.split().str.len()
    shortest = np.where(frame["label"] == 1, 50, 100)
    foreign = text.apply(lambda s: sum(c.isalpha() and ord(c) > 127 for c in s) / max(1, len(s)))
    shouting = text.str.count(r"[A-Z]") / text.str.count(r"[A-Za-z]").clip(lower=1)
    indonesian = text.str.lower().str.findall(r"[a-z]+").apply(lambda w: np.mean([x in _INDONESIAN for x in w]) if w else 0)
    keep = (words >= shortest) & (words <= 400) & ~text.str.contains(r"http|www\.") & (foreign < .02) & (shouting < .15) & (indonesian > .08)
    return frame[keep].reset_index(drop=True)
