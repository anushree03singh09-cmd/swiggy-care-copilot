"""Part E Task 5: Conversation buffer, key facts, and vector memory with token guard."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from src.rag import cosine_sim
from src.text import encode_embeddings

MAX_CONTEXT_TOKENS = 150

_NAME_RE = re.compile(r"\b(?:i am|my name is)\s+([A-Za-z]+)", re.IGNORECASE)
_CITY_RE = re.compile(r"\bfrom\s+([A-Za-z][A-Za-z\s\-]{1,30}?)(?:[.,!?]|$)", re.IGNORECASE)
_ORDER_RE = re.compile(r"\bORD\d{6}\b")


def approx_tokens(text: str) -> int:
    """Approximate token count as whitespace-separated words."""
    return len(text.split())


class Memory:
    """Three-part session memory: buffer, key facts, and sentence-embedding vector memory."""

    def __init__(self, max_context_tokens: int = MAX_CONTEXT_TOKENS) -> None:
        self.max_context_tokens = max_context_tokens
        self.buffer: list[dict[str, str]] = []
        self.key_facts: dict[str, str] = {}
        self.vector_memory: list[dict[str, Any]] = []
        self.turn_counter: int = 0
        self.dropped_turns_count: int = 0

    def add_user_turn(self, text: str) -> None:
        self.turn_counter += 1
        turn_num = self.turn_counter
        self.buffer.append({"role": "user", "text": text})

        # Update key facts safely.
        m_name = _NAME_RE.search(text)
        if m_name:
            self.key_facts["name"] = m_name.group(1).strip().rstrip(".,")
        m_city = _CITY_RE.search(text)
        if m_city:
            city_val = m_city.group(1).strip().rstrip(".,")
            # Avoid capturing non-city prepositional phrases like "from Pune" -> OK, skip "from the".
            if city_val.lower() not in {"the", "my", "a", "an"}:
                self.key_facts["city"] = city_val
        m_ord = _ORDER_RE.search(text)
        if m_ord:
            self.key_facts["last_order_id"] = m_ord.group(0)

        # Embed and store in vector memory (never pruned).
        try:
            vec = encode_embeddings([text])[0]
        except Exception:
            vec = np.zeros(384, dtype=np.float32)

        self.vector_memory.append(
            {
                "turn": turn_num,
                "text": text,
                "vector": vec,
            }
        )

    def add_ai_turn(self, text: str) -> None:
        self.buffer.append({"role": "AI", "text": text})

    def get_fact(self, key: str, default: str = "") -> str:
        return self.key_facts.get(key, default)

    def recall(self, query: str, k: int = 2, exclude_last_turn: bool = True) -> list[dict[str, Any]]:
        """Return top-k most similar past user turns by cosine similarity."""
        candidates = self.vector_memory[:-1] if (exclude_last_turn and len(self.vector_memory) > 1) else self.vector_memory
        if not candidates:
            return []
        try:
            q_vec = encode_embeddings([query])[0]
        except Exception:
            return []

        scored: list[dict[str, Any]] = []
        for item in candidates:
            sim = cosine_sim(q_vec, item["vector"])
            scored.append(
                {
                    "turn": int(item["turn"]),
                    "text": item["text"],
                    "score": float(sim),
                }
            )
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]

    def history_for_prompt(self) -> tuple[list[dict[str, str]], int, bool]:
        """Return most recent buffer turns fitting within MAX_CONTEXT_TOKENS."""
        selected: list[dict[str, str]] = []
        used_tokens = 0
        for turn in reversed(self.buffer):
            t_tokens = approx_tokens(f"{turn['role']}: {turn['text']}")
            if selected and (used_tokens + t_tokens > self.max_context_tokens):
                break
            if not selected and t_tokens > self.max_context_tokens:
                selected.append(turn)
                used_tokens = t_tokens
                break
            selected.append(turn)
            used_tokens += t_tokens

        selected.reverse()
        dropped = len(selected) < len(self.buffer)
        self.dropped_turns_count = len(self.buffer) - len(selected)
        return selected, used_tokens, dropped
