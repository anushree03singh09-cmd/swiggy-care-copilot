"""Part D: Prompt construction, deterministic mock LLM, and grounded RAG answer()."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.rag import load_section_store, retrieve

SYSTEM_PROMPT_PATH = Path("prompts/system_prompt.md")
MIN_SCORE: float = 0.42  # Calibrate from your Part D evaluation & hallucination run.

_TAG_RE = re.compile(r"^\[([^\]]+)\]\s*(.*)$")


def _load_static_sections() -> dict[str, str]:
    text = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8") if SYSTEM_PROMPT_PATH.exists() else ""
    sections: dict[str, str] = {}
    current_key: str | None = None
    buf: list[str] = []
    for line in text.splitlines():
        m = re.match(r"^(Goal|Constraint|Format|Example):\s*(.*)$", line)
        if m:
            if current_key is not None:
                sections[current_key] = "\n".join(buf).strip()
            current_key = m.group(1)
            buf = [m.group(2)] if m.group(2) else []
        elif current_key is not None and not line.startswith("Context:"):
            buf.append(line)
    if current_key is not None:
        sections[current_key] = "\n".join(buf).strip()
    return sections


def _format_chunk(chunk: dict[str, Any] | str) -> str:
    if isinstance(chunk, str):
        stripped = chunk.strip()
        if stripped.startswith("["):
            return stripped
        return f"[P00] {stripped}"
    tag = chunk.get("source_tag") or chunk.get("policy_id") or chunk.get("chunk_id") or "P00"
    tag = str(tag).strip("[]")
    body = " ".join(str(chunk.get("text", "")).split())
    return f"[{tag}] {body}"


def build_prompt(
    query: str,
    chunks: list[dict[str, Any] | str],
    history: list[dict[str, str]] | None = None,
    sufficient: bool | None = None,
) -> str:
    """Build one prompt string with Goal, Context, Constraint, Format, and Example."""
    sec = _load_static_sections()
    goal = sec.get(
        "Goal",
        "Answer Swiggy Care policy questions strictly from retrieved context without inventing rules.",
    )
    constraint = sec.get(
        "Constraint",
        "Answer only from the context, cite the policy ID, say so plainly when missing, and stay under 80 words.",
    )
    fmt = sec.get(
        "Format",
        "Concise grounded sentence ending with [POLICY_ID] or [MEMORY], or 'No policy found for this question.'.",
    )
    example = sec.get(
        "Example",
        "1) Grounded: Wallet refunds are instant once approved. [P02]\n"
        "2) Refusal: No policy found for this question.",
    )

    is_sufficient = bool(chunks) if sufficient is None else sufficient
    if not is_sufficient or not chunks:
        context_block = "INSUFFICIENT"
    else:
        formatted = [_format_chunk(c) for c in chunks]
        context_block = "\n".join(f"- {item}" for item in formatted)

    history_block = ""
    if history:
        turns = [f"{h.get('role', 'user')}: {h.get('content', '')}" for h in history[-4:]]
        history_block = "\nRecent history:\n" + "\n".join(turns)

    return (
        f"Goal: {goal}\n\n"
        f"Context:\n{context_block}\n{history_block}\n"
        f"Question: {query}\n\n"
        f"Constraint: {constraint}\n\n"
        f"Format: {fmt}\n\n"
        f"Example:\n{example}"
    )


def mock_llm(prompt: str) -> str:
    """Deterministic local mock LLM grounded solely in the first Context chunk."""
    m = re.search(r"Context:\n(.*?)\n(?:Recent history:|Question:)", prompt, flags=re.DOTALL)
    ctx_raw = m.group(1).strip() if m else ""
    if not ctx_raw or ctx_raw.upper().startswith("INSUFFICIENT"):
        return "No policy found for this question."

    first_line = ""
    for line in ctx_raw.splitlines():
        cleaned = line.lstrip("- ").strip()
        if cleaned:
            first_line = cleaned
            break
    if not first_line:
        return "No policy found for this question."

    tm = _TAG_RE.match(first_line)
    tag = tm.group(1).strip() if tm else "P00"
    body = tm.group(2).strip() if tm else first_line
    # Strip markdown heading if present and trim to ~65 words to satisfy <80-word cap.
    body = re.sub(r"^P\d+\s*-\s*[^\n]+\s*", "", body).strip()
    words = body.split()
    if len(words) > 65:
        body = " ".join(words[:65]).rstrip(".,;") + "."
    elif body and not body.endswith((".", "!", "?")):
        body += "."
    return f"{body} [{tag}]"


def answer(
    query: str,
    k: int = 3,
    min_score: float = MIN_SCORE,
    history: list[dict[str, str]] | None = None,
    store: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Retrieve chunks, gate on min_score, build prompt, and invoke mock_llm."""
    hits = retrieve(query=query, k=k, store=store)
    top_score = hits[0]["score"] if hits else 0.0
    sufficient = bool(hits) and top_score >= min_score
    prompt = build_prompt(query=query, chunks=hits, history=history, sufficient=sufficient)
    response = mock_llm(prompt)
    return {
        "query": query,
        "answer": response,
        "top_score": float(top_score),
        "sufficient": sufficient,
        "citations": [h["policy_id"] for h in hits] if sufficient else [],
        "chunks": hits,
    }
