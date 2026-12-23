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

_SECTION_RE = re.compile(r"^##\s+(P\d+)\b.*$", re.MULTILINE)

OFFICIAL_EVAL_QUESTIONS: list[tuple[int, str, str]] = [
    (1, "My food reached after an hour, do I get anything for the wait?", "P01"),
    (2, "How long until the money is back in my bank account after cancelling?", "P02"),
    (3, "They forgot to include my raita", "P03"),
    (4, "The biryani was stone cold and soggy when it arrived", "P04"),
    (5, "Amount debited from my UPI but the order did not go through", "P05"),
    (6, "Can I pay by cash for a 3000 rupee order?", "P06"),
    (7, "I changed my mind right after placing the order, any charge?", "P07"),
    (8, "Can I use two coupons together?", "P08"),
    (9, "I got a new SIM and need to update my registered number", "P09"),
    (10, "The app freezes whenever I open the cart", "P10"),
    (11, "Do Gold members pay delivery fee on small orders?", "P11"),
    (12, "Nobody solved my issue for three days, who do I talk to?", "P12"),
]

OUT_OF_SCOPE_QUESTIONS: list[str] = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]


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
    """Cut the whole handbook into fixed-size character chunks (default 200 chars)."""
    if size <= 0:
        raise ValueError("size must be positive")
    chunks: list[dict[str, Any]] = []
    for i in range(0, len(policy_text), size):
        piece = policy_text[i : i + size]
        chunks.append(
            {
                "chunk_id": f"FIXED_{i // size:03d}",
                "policy_id": f"FIXED_{i // size:03d}",
                "start": i,
                "end": i + len(piece),
                "text": piece,
            }
        )
    return chunks


def find_mid_boundary_fixed_chunks(
    fixed_chunks: list[dict[str, Any]],
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Return fixed-size chunks that start or end mid-word or mid-sentence."""
    examples: list[dict[str, Any]] = []
    for chunk in fixed_chunks:
        text = chunk["text"]
        if not text:
            continue
        starts_mid = text[0].islower() or text[0].isalnum()
        ends_mid = not text.endswith((".", "!", "?", "\n"))
        if starts_mid and ends_mid:
            examples.append(chunk)
        if len(examples) >= limit:
            break
    if len(examples) < limit:
        for chunk in fixed_chunks:
            if chunk not in examples:
                examples.append(chunk)
            if len(examples) >= limit:
                break
    return examples


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity from scratch via dot product and L2 norms."""
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def verify_cosine_similarity(vectors: np.ndarray, n_pairs: int = 30, seed: int = 42) -> float:
    """Verify cosine_sim matches sklearn within 1e-6 and return max abs diff."""
    if len(vectors) < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    n = len(vectors)
    max_diff = 0.0
    for _ in range(max(n_pairs, 20)):
        i, j = rng.integers(0, n, size=2)
        ours = cosine_sim(vectors[i], vectors[j])
        ref = float(sk_cosine_similarity(vectors[i : i + 1], vectors[j : j + 1])[0, 0])
        diff = abs(ours - ref)
        if diff > max_diff:
            max_diff = diff
    assert max_diff < 1e-6, f"cosine_sim diff exceeded 1e-6: {max_diff}"
    return float(max_diff)


def embed_chunks(
    chunks: list[dict[str, Any]],
    model_name: str = EMBEDDING_MODEL_NAME,
) -> np.ndarray:
    """Embed chunk texts with all-MiniLM-L6-v2 and assert 384 columns."""
    texts = [c["text"] for c in chunks]
    emb = encode_embeddings(texts, model_name=model_name)
    assert emb.ndim == 2 and emb.shape[1] == 384, f"Expected (N, 384), got {emb.shape}"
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
    return [
        {
            "chunk_id": rec["chunk_id"],
            "policy_id": rec.get("policy_id", rec["chunk_id"]),
            "text": rec["text"],
            "vector": vec,
        }
        for rec, vec in zip(records, vectors)
    ]


def build_store_from_chunks(
    chunks: list[dict[str, Any]],
    vectors: np.ndarray,
) -> list[dict[str, Any]]:
    """Build an in-memory retrieval store from chunks and their embedding matrix."""
    assert len(chunks) == len(vectors), "Chunks and vectors length mismatch"
    return [
        {
            "chunk_id": c["chunk_id"],
            "policy_id": c.get("policy_id", c["chunk_id"]),
            "text": c["text"],
            "vector": vec,
        }
        for c, vec in zip(chunks, vectors)
    ]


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
        "section_chunks": sec_chunks,
        "section_vectors": sec_vecs,
        "fixed_chunks": fixed_chunks,
        "fixed_vectors": fixed_vecs,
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
    if not store:
        return []
    q_vec = encode_embeddings([query], model_name=model_name)[0]

    scored = [
        {
            "chunk_id": item["chunk_id"],
            "policy_id": item.get("policy_id", item["chunk_id"]),
            "text": item["text"],
            "score": cosine_sim(q_vec, item["vector"]),
        }
        for item in store
    ]
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]


def keyword_retrieve(query: str, chunks: list[dict[str, Any]], k: int = 3) -> list[dict[str, Any]]:
    """Baseline keyword retriever: count of lowercased non-stop query words in chunk."""
    tokens = {
        t
        for t in re.findall(r"[a-z0-9]+", query.lower())
        if t not in ENGLISH_STOP_WORDS
    }
    scored = []
    for item in chunks:
        text_lower = item["text"].lower()
        hits = sum(1 for tok in tokens if re.search(rf"\b{re.escape(tok)}\b", text_lower))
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


def _fixed_chunk_matches_policy(chunk_text: str, policy_id: str, policy_text: str) -> bool:
    """Check whether a fixed-size chunk overlaps the text of the expected policy section."""
    sections = {c["policy_id"]: c["text"] for c in chunk_by_section(policy_text)}
    target = sections.get(policy_id, "")
    if not target:
        return False
    probe = " ".join(chunk_text.split())
    if not probe:
        return False
    # Check direct substring overlap or shared distinctive tokens from the section body.
    if probe in " ".join(target.split()):
        return True
    target_lines = [ln.strip() for ln in target.splitlines()[1:] if len(ln.strip()) > 20]
    return any(ln[:40] in chunk_text for ln in target_lines)


def evaluate_retrieval(policy_path: Path = POLICIES_PATH) -> dict[str, Any]:
    """Evaluate section semantic, fixed semantic, and keyword baseline on the 12 questions."""
    policy_text = policy_path.read_text(encoding="utf-8")
    info = build_and_save_store(policy_path)

    sec_store = build_store_from_chunks(info["section_chunks"], info["section_vectors"])
    fixed_store = build_store_from_chunks(info["fixed_chunks"], info["fixed_vectors"])

    rows: list[dict[str, Any]] = []
    sec_h1 = sec_h3 = fix_h1 = fix_h3 = kw_h1 = kw_h3 = 0

    for num, question, expected in OFFICIAL_EVAL_QUESTIONS:
        s_hits = retrieve(question, k=3, store=sec_store)
        f_hits = retrieve(question, k=3, store=fixed_store)
        k_hits = keyword_retrieve(question, sec_store, k=3)

        s_top1 = s_hits[0]["policy_id"] if s_hits else ""
        s_top3 = [h["policy_id"] for h in s_hits]
        f_top1_ok = _fixed_chunk_matches_policy(f_hits[0]["text"], expected, policy_text) if f_hits else False
        f_top3_ok = any(_fixed_chunk_matches_policy(h["text"], expected, policy_text) for h in f_hits)
        k_top1 = k_hits[0]["policy_id"] if k_hits else ""
        k_top3 = [h["policy_id"] for h in k_hits]

        sec_h1 += int(s_top1 == expected)
        sec_h3 += int(expected in s_top3)
        fix_h1 += int(f_top1_ok)
        fix_h3 += int(f_top3_ok)
        kw_h1 += int(k_top1 == expected)
        kw_h3 += int(expected in k_top3)

        rows.append(
            {
                "num": num,
                "question": question,
                "expected": expected,
                "sec_top1": s_top1,
                "sec_score": s_hits[0]["score"] if s_hits else 0.0,
                "sec_top3": s_top3,
                "fixed_top1_id": f_hits[0]["chunk_id"] if f_hits else "",
                "fixed_top1_ok": f_top1_ok,
                "fixed_top3_ok": f_top3_ok,
                "kw_top1": k_top1,
                "kw_top3": k_top3,
            }
        )

    return {
        "info": info,
        "rows": rows,
        "metrics": {
            "section_hit_at_1": (sec_h1, 12),
            "section_hit_at_3": (sec_h3, 12),
            "fixed_hit_at_1": (fix_h1, 12),
            "fixed_hit_at_3": (fix_h3, 12),
            "keyword_hit_at_1": (kw_h1, 12),
            "keyword_hit_at_3": (kw_h3, 12),
        },
    }
