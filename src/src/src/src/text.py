"""Part C: Ticket text cleaning, TF-IDF utilities, classifiers, and routing."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

try:
    from nltk.stem import PorterStemmer

    _STEMMER: PorterStemmer | None = PorterStemmer()
except Exception:  # pragma: no cover
    _STEMMER = None

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False

try:
    from sentence_transformers import SentenceTransformer

    HAS_ST = True
except ImportError:  # pragma: no cover
    HAS_ST = False

SEED = 42
TICKETS_PATH = Path("data/raw/tickets.csv")
TFIDF_MODEL_PATH = Path("models/ticket_tfidf_v1.pkl")
MLP_WEIGHTS_PATH = Path("models/ticket_mlp_v1.pt")
MLP_META_PATH = Path("models/ticket_mlp_meta.json")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#\w+")
_ORDER_REF_RE = re.compile(r"\border\s*#?ord\d+\b|\bord\d+\b")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")


def clean_text(s: str) -> list[str]:
    """Lowercase, strip URLs/mentions/hashtags/order refs, remove punctuation/digits, tokenize."""
    if not isinstance(s, str):
        s = "" if s is None else str(s)
    text = s.lower()
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _HASHTAG_RE.sub(" ", text)
    text = _ORDER_REF_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text.split() if text else []


def _stem_token(tok: str) -> str:
    if _STEMMER is not None:
        return _STEMMER.stem(tok)
    # Lightweight deterministic fallback if NLTK is unavailable.
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ing") and len(tok) > 5:
        return tok[:-3]
    if tok.endswith("ed") and len(tok) > 4:
        return tok[:-2]
    if tok.endswith("s") and len(tok) > 3:
        return tok[:-1]
    return tok


def preprocess(s: str) -> str:
    """Clean text, remove English stop words, and apply stemming."""
    tokens = [t for t in clean_text(s) if t not in ENGLISH_STOP_WORDS and len(t) > 1]
    stemmed = [_stem_token(t) for t in tokens]
    return " ".join(stemmed)


def light_clean_text(s: str) -> str:
    """Lightly clean (unstemmed) text for sentence embeddings."""
    return " ".join(clean_text(s))


def tfidf_manual(corpus: list[str], doc_index: int, term: str) -> float:
    """Compute manual TF * IDF using tf = count/len(doc) and idf = log(N / df)."""
    if not corpus or doc_index < 0 or doc_index >= len(corpus):
        raise IndexError("doc_index out of range for corpus")
    tokenized_docs = [doc.split() for doc in corpus]
    doc_tokens = tokenized_docs[doc_index]
    if not doc_tokens:
        return 0.0

    term_norm = _stem_token(term.lower().strip())
    tf = doc_tokens.count(term_norm) / len(doc_tokens)
    df = sum(1 for toks in tokenized_docs if term_norm in set(toks))
    if df == 0 or tf == 0.0:
        return 0.0
    idf = math.log(len(corpus) / df)
    return float(tf * idf)


def build_bow_and_tfidf(texts: list[str]) -> dict[str, Any]:
    """Build BoW and TF-IDF matrices and compute shape, vocab size, and % zero cells."""
    bow_vec = CountVectorizer()
    tfidf_vec = TfidfVectorizer()

    X_bow = bow_vec.fit_transform(texts)
    X_tfidf = tfidf_vec.fit_transform(texts)

    bow_total = X_bow.shape[0] * X_bow.shape[1]
    tfidf_total = X_tfidf.shape[0] * X_tfidf.shape[1]

    bow_zero_pct = 100.0 * (1.0 - (X_bow.nnz / bow_total)) if bow_total else 0.0
    tfidf_zero_pct = 100.0 * (1.0 - (X_tfidf.nnz / tfidf_total)) if tfidf_total else 0.0

    return {
        "bow_vocab_size": len(bow_vec.vocabulary_),
        "bow_shape": X_bow.shape,
        "bow_zero_pct": float(bow_zero_pct),
        "tfidf_vocab_size": len(tfidf_vec.vocabulary_),
        "tfidf_shape": X_tfidf.shape,
        "tfidf_zero_pct": float(tfidf_zero_pct),
        "X_bow": X_bow,
        "X_tfidf": X_tfidf,
    }


if HAS_TORCH:

    class TicketMLP(nn.Module):
        """Small PyTorch classifier over 384-dim sentence embeddings."""

        def __init__(self, input_dim: int = 384, hidden_dim: int = 128, num_classes: int = 6, dropout: float = 0.3) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)


def encode_embeddings(texts: list[str], model_name: str = EMBEDDING_MODEL_NAME) -> np.ndarray:
    """Encode lightly cleaned texts with all-MiniLM-L6-v2 and assert 384 columns."""
    if not HAS_ST:
        raise RuntimeError("sentence-transformers is not installed. Install it to train Classifier 2.")
    encoder = SentenceTransformer(model_name, device="cpu")
    emb = encoder.encode(texts, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    emb = np.asarray(emb, dtype=np.float32)
    assert emb.ndim == 2 and emb.shape[1] == 384, f"Expected (N, 384) embeddings, got {emb.shape}"
    return emb


def train_classifiers(tickets_path: str | Path = TICKETS_PATH) -> dict[str, Any]:
    """Train Classifier 1 (TF-IDF + LogReg) and Classifier 2 (MiniLM + PyTorch MLP)."""
    df = pd.read_csv(tickets_path)
    labels = sorted(df["category"].unique().tolist())
    label_to_id = {lbl: i for i, lbl in enumerate(labels)}
    id_to_label = {i: lbl for lbl, i in label_to_id.items()}

    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        random_state=SEED,
        stratify=df["category"],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_prep = [preprocess(t) for t in train_df["ticket_text"]]
    test_prep = [preprocess(t) for t in test_df["ticket_text"]]
    y_train_str = train_df["category"].tolist()
    y_test_str = test_df["category"].tolist()

    # Classifier 1: TF-IDF + Logistic Regression
    tfidf_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
            ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]
    )
    tfidf_pipe.fit(train_prep, y_train_str)
    tfidf_pred = tfidf_pipe.predict(test_prep)
    tfidf_macro_f1 = float(f1_score(y_test_str, tfidf_pred, labels=labels, average="macro"))
    tfidf_cm = confusion_matrix(y_test_str, tfidf_pred, labels=labels)
    tfidf_report = classification_report(y_test_str, tfidf_pred, labels=labels, output_dict=True, zero_division=0)

    TFIDF_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(tfidf_pipe, TFIDF_MODEL_PATH)

    result: dict[str, Any] = {
        "labels": labels,
        "class_counts": df["category"].value_counts().to_dict(),
        "test_df": test_df,
        "tfidf_pred": tfidf_pred,
        "tfidf_macro_f1": tfidf_macro_f1,
        "tfidf_cm": tfidf_cm,
        "tfidf_report": tfidf_report,
    }

    # Classifier 2: Sentence Embeddings + PyTorch MLP
    if HAS_TORCH and HAS_ST:
        torch.manual_seed(SEED)
        np.random.seed(SEED)

        train_light = [light_clean_text(t) for t in train_df["ticket_text"]]
        test_light = [light_clean_text(t) for t in test_df["ticket_text"]]
        X_tr_emb = encode_embeddings(train_light)
        X_te_emb = encode_embeddings(test_light)

        y_tr_idx = np.array([label_to_id[c] for c in y_train_str], dtype=np.int64)
        y_te_idx = np.array([label_to_id[c] for c in y_test_str], dtype=np.int64)

        ds = TensorDataset(torch.from_numpy(X_tr_emb), torch.from_numpy(y_tr_idx))
        loader = DataLoader(ds, batch_size=32, shuffle=True)

        model = TicketMLP(input_dim=384, hidden_dim=128, num_classes=len(labels), dropout=0.3)
        criterion = nn.CrossEntropyLoss()
        lr = 1e-3
        weight_decay = 1e-4
        epochs = 120
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        loss_history: list[dict[str, float | int]] = []
        for epoch in range(1, epochs + 1):
            model.train()
            epoch_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()          # 1. clear gradients
                logits = model(xb)             # 2. forward pass
                loss = criterion(logits, yb)   # 3. loss
                loss.backward()                # 4. backward pass
                optimizer.step()               # 5. parameter update
                epoch_loss += float(loss.item()) * len(xb)
            avg_loss = epoch_loss / len(ds)
            if epoch % 10 == 0:
                loss_history.append({"epoch": epoch, "train_loss": avg_loss})

        model.eval()
        with torch.no_grad():
            test_logits = model(torch.from_numpy(X_te_emb))
            mlp_pred_idx = torch.argmax(test_logits, dim=1).numpy()

        mlp_pred = [id_to_label[int(i)] for i in mlp_pred_idx]
        mlp_macro_f1 = float(f1_score(y_test_str, mlp_pred, labels=labels, average="macro"))
        mlp_cm = confusion_matrix(y_test_str, mlp_pred, labels=labels)
        mlp_report = classification_report(y_test_str, mlp_pred, labels=labels, output_dict=True, zero_division=0)

        torch.save(model.state_dict(), MLP_WEIGHTS_PATH)
        MLP_META_PATH.write_text(
            json.dumps(
                {
                    "labels": labels,
                    "label_to_id": label_to_id,
                    "id_to_label": {str(k): v for k, v in id_to_label.items()},
                    "embedding_model": EMBEDDING_MODEL_NAME,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "epochs": epochs,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        result.update(
            {
                "mlp_pred": mlp_pred,
                "mlp_macro_f1": mlp_macro_f1,
                "mlp_cm": mlp_cm,
                "mlp_report": mlp_report,
                "mlp_loss_history": loss_history,
                "mlp_test_acc": float((mlp_pred_idx == y_te_idx).mean()),
            }
        )

    return result


def classify_ticket(text: str) -> tuple[str, float]:
    """Route an incoming ticket using the chosen TF-IDF classifier, returning (category, confidence)."""
    if not TFIDF_MODEL_PATH.exists():
        raise FileNotFoundError(f"Classifier artifact missing at {TFIDF_MODEL_PATH}. Run Part C training first.")
    pipe = joblib.load(TFIDF_MODEL_PATH)
    cleaned = preprocess(text)
    probs = pipe.predict_proba([cleaned])[0]
    best_idx = int(np.argmax(probs))
    category = str(pipe.classes_[best_idx])
    confidence = float(probs[best_idx])
    return category, confidence
