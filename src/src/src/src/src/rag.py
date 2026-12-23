"""Part D: Policy chunking, embeddings, cosine similarity, store, and retrieval."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity

from src.text import EMBEDDING_MODEL_NAME, encode_embeddings

POLICIES_PATH = Path("data/raw/policies.md")
STORE_META_PATH = Path("data/processed/policy_store_meta.json")
STORE_VECTORS_PATH = Path("data/processed/policy_store_vectors.npy")

_SECTION_RE = re.compile(r"^##\s+(P\d+)\s*-\s*(.+)$", re.MULTILINE)


def chunk_by_section(policy_text: str) -> list[dict[str, str]]:
    """Return one chunk per policy section (P01..P12), keeping policy ID attached."""
    matches = list(_SECTION_RE.finditer(policy_text))
    chunks: list[dict[str, str]] = []
    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(policy_text)
        section_text = policy_text[start:end].strip()
        policy_id = match.group(1).strip()
        chunks.append(
            {
                "chunk_id": policy_id,
                "policy_id": policy_id,
                "text": section_text,
            }
        )
    return chunks


def chunk_fixed_size(policy_text: str, size: int = 200) -> list[dict[str, Any]]:
    """Cut the handbook into fixed-size character chunks (default 200 chars)."""
    text = policy_text
    chunks: list[dict[str, Any]] = []
    for i in range(0, len(text), size):
        piece = text[i : i + size]
        chunks.append(
            {
                "chunk_id": f"FIXED_{i // size:03d}",
                "start": i,
                "end": i + len(piece),
                "text": piece,
            }
        )
    return chunks


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity from scratch via dot product and L2 norms."""
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def verify_cosine_similarity(vectors: np.ndarray, n_pairs: int = 30) -> float:
    """Verify cosine_sim matches sklearn within 1e-6 and return max abs diff."""
    rng = np.random.default_rng(42)
    n = len(vectors)
    max_diff = 0.0
    for _ in range(n_pairs):
        i, j = rng.integers(0, n, size=2)
        ours = cosine_sim(vectors[i], vectors[j])
        ref = float(sk_cosine_similarity(vectors[i : i + 1], vectors[j : j + 1])[0, 0])
        diff = abs(ours - ref)
        if diff > max_diff:
            max_diff = diff
    assert max_diff < 1e-6, f"cosine_sim diff exceeded 1e-6: {max_diff}"
    return float(max_diff)


def embed_chunks(chunks: list[dict[str, Any]], model_name: str = EMBEDDING_MODEL_NAME) -> np.ndarray:
    """Embed chunk texts with all-MiniLM-L6-v2 and assert 384 columns."""
    texts = [c["text"] for c in chunks]
    emb = encode_embeddings(texts, model_name=model_name)
    assert emb.shape[1] == 384, f"Expected 384 embedding dims, got {emb.shape}"
    return emb


def save_section_store(
    chunks: list[dict[str, str]],
    vectors: np.ndarray,
    meta_path: Path = STORE_META_PATH,
    vectors_path: Path = STORE_VECTORS_PATH,
) -> None:
    """Persist section-chunk store as plain JSON metadata + .npy vectors."""
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    records = [
        {
            "chunk_id": c["chunk_id"],
            "policy_id": c["policy_id"],
            "text": c["text"],
        }
        for c in chunks
    ]
    meta_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    np.save(vectors_path, vectors.astype(np.float32))


def load_section_store(
    meta_path: Path = STORE_META_PATH,
    vectors_path: Path = STORE_VECTORS_PATH,
) -> list[dict[str, Any]]:
    """Load plain-file section store with chunk_id, policy_id, text, and vector."""
    records = json.loads(meta_path.read_text(encoding="utf-8"))
    vectors = np.load(vectors_path)
    assert len(records) == len(vectors), "Store metadata and vector count mismatch"
    store: list[dict[str, Any]] = []
    for rec, vec in zip(records, vectors):
        store.append(
            {
                "chunk_id": rec["chunk_id"],
                "policy_id": rec.get("policy_id", rec["chunk_id"]),
                "text": rec["text"],
                "vector": vec,
            }
        )
    return store


def build_and_save_store(policy_path: Path = POLICIES_PATH) -> dict[str, Any]:
    """Chunk policies, verify cosine_sim on both chunkers, and persist section store."""
    policy_text = policy_path.read_text(encoding="utf-8")
    sec_chunks = chunk_by_section(policy_text)
    fixed_chunks = chunk_fixed_size(policy_text, size=200)

    assert len(sec_chunks) == 12, f"Expected 12 policy sections, got {len(sec_chunks)}"

    sec_vecs = embed_chunks(sec_chunks)
    fixed_vecs = embed_chunks(fixed_chunks)

    sec_diff = verify_cosine_similarity(sec_vecs, n_pairs=30)
    fixed_diff = verify_cosine_similarity(fixed_vecs, n_pairs=30)
    save_section_store(sec_chunks, sec_vecs)

    return {
        "section_count": len(sec_chunks),
        "fixed_count": len(fixed_chunks),
        "section_shape": sec_vecs.shape,
        "fixed_shape": fixed_vecs.shape,
        "max_cosine_diff_section": sec_diff,
        "max_cosine_diff_fixed": fixed_diff,
        "fixed_chunks": fixed_chunks,
    }


def retrieve(
    query: str,
    k: int = 3,
    store: list[dict[str, Any]] | None = None,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> list[dict[str, Any]]:
    """Embed query, score every chunk by cosine_sim, and return top k descending."""
    if store is None:
        store = load_section_store()
    q_vec = encode_embeddings([query], model_name=model_name)[0]

    scored: list[dict[str, Any]] = []
    for item in store:
        score = cosine_sim(q_vec, item["vector"])
        scored.append(
            {
                "chunk_id": item["chunk_id"],
                "policy_id": item.get("policy_id", item["chunk_id"]),
                "text": item["text"],
                "score": float(score),
            }
        )
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]


def keyword_retrieve(query: str, chunks: list[dict[str, Any]], k: int = 3) -> list[dict[str, Any]]:
    """Baseline keyword retriever: count of lowercased non-stop query words in chunk."""
    tokens = [
        t
        for t in re.findall(r"[a-z0-9]+", query.lower())
        if t not in ENGLISH_STOP_WORDS
    ]
    token_set = set(tokens)
    scored: list[dict[str, Any]] = []
    for item in chunks:
        text_lower = item["text"].lower()
        hits = sum(1 for tok in token_set if re.search(rf"\b{re.escape(tok)}\b", text_lower))
        scored.append(
            {
                "chunk_id": item["chunk_id"],
                "policy_id": item.get("policy_id", item["chunk_id"]),
                "text": item["text"],
                "score": float(hits),
            }
        )
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]
