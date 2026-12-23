"""Part E Tasks 2-4: Four-stage care agent with validation, rules, and memory."""

from __future__ import annotations

import re
from typing import Any

from src.llm import build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

_ORD_TOKEN_RE = re.compile(r"\bORD\d+\b", re.IGNORECASE)
_WELL_FORMED_ORD_RE = re.compile(r"^ORD\d{6}$")
_COMP_KEYWORDS_RE = re.compile(r"\b(late|delay|delayed|compensation|credit|eta|promised)\b", re.IGNORECASE)
_MEMORY_RECALL_RE = re.compile(
    r"\b(remind me|what did i ask|earlier|my name|which order|remember)\b",
    re.IGNORECASE,
)


def _extract_order_ids(text: str) -> list[str]:
    return [m.group(0).upper() for m in _ORD_TOKEN_RE.finditer(text)]


def run_agent(message: str, session: Memory | None = None) -> dict[str, Any]:
    """Execute Perceive -> Reason -> Act -> Observe and return answer + trace."""
    mem = session if session is not None else Memory()
    trace: list[dict[str, Any]] = []

    raw_text = message if isinstance(message, str) else ""
    stripped = raw_text.strip()

    # 1. Perceive
    raw_ids = _extract_order_ids(stripped)
    try:
        category, confidence = classify_ticket(stripped) if stripped else ("unknown", 0.0)
    except Exception:
        category, confidence = ("unknown", 0.0)

    perceived = {
        "raw_text": raw_text,
        "order_ids": raw_ids,
        "category": category,
        "confidence": confidence,
    }

    # Record user turn into memory (if non-empty)
    if stripped:
        mem.add_user_turn(stripped)

    # 2. Reason & Validation
    if not stripped:
        thought = "Empty or whitespace-only message; refuse politely without calling any tool."
        trace.append(
            {
                "thought": thought,
                "action": "refuse",
                "action_input": {"reason": "empty_message"},
                "observation": "Polite refusal: empty message.",
            }
        )
        reply = "Please share your question or order ID so I can help."
        mem.add_ai_turn(reply)
        return {"answer": reply, "trace": trace, "perceived": perceived, "memory": mem}

    malformed_ids = [oid for oid in raw_ids if not _WELL_FORMED_ORD_RE.match(oid)]
    if malformed_ids:
        thought = f"Malformed order ID {malformed_ids[0]}; refuse politely without calling any tool."
        trace.append(
            {
                "thought": thought,
                "action": "refuse",
                "action_input": {"malformed_order_id": malformed_ids[0]},
                "observation": "Polite refusal: malformed order ID.",
            }
        )
        reply = (
            f"The order ID {malformed_ids[0]} does not match the expected ORD followed by 6 digits format. "
            "Please check and share a valid order ID."
        )
        mem.add_ai_turn(reply)
        return {"answer": reply, "trace": trace, "perceived": perceived, "memory": mem}

    valid_ids = [oid for oid in raw_ids if _WELL_FORMED_ORD_RE.match(oid)]
    remembered_oid = mem.get_fact("last_order_id", "")
    is_comp_query = bool(_COMP_KEYWORDS_RE.search(stripped))
    is_memory_query = bool(_MEMORY_RECALL_RE.search(stripped))

    target_order_id = valid_ids[0] if valid_ids else (remembered_oid if is_comp_query and remembered_oid else "")

    actions: list[tuple[str, Any]] = []
    if target_order_id:
        actions.append(("get_order_details", target_order_id))
        if category == "late_delivery" or is_comp_query:
            actions.append(("check_delay_compensation", target_order_id))
        actions.append(("predict_refund_risk", target_order_id))

    if category != "late_delivery" and not target_order_id and not is_memory_query:
        actions.append(("search_policy", stripped))
    elif category == "late_delivery" and not target_order_id:
        actions.append(("search_policy", stripped))

    thought = (
        f"Category={category} ({confidence:.2f}); valid_order_id={target_order_id or 'none'}; "
        f"memory_query={is_memory_query}; planned_tools={[a[0] for a in actions]}."
    )

    # 3. Act & 4. Observe
    context_chunks: list[dict[str, Any]] = []
    order_not_found = False

    if is_memory_query:
        recalled = mem.recall(stripped, k=2, exclude_last_turn=True)
        name_fact = mem.get_fact("name", "not recorded")
        city_fact = mem.get_fact("city", "not recorded")
        ord_fact = mem.get_fact("last_order_id", "not recorded")
        top_recall = recalled[0] if recalled else None
        mem_summary = (
            f"Customer name: {name_fact}; city: {city_fact}; last order ID: {ord_fact}."
            + (
                f" Recalled turn {top_recall['turn']} (sim={top_recall['score']:.3f}): {top_recall['text']}"
                if top_recall
                else ""
            )
        )
        context_chunks.append({"source_tag": "MEMORY", "text": mem_summary})
        trace.append(
            {
                "thought": thought,
                "action": "memory_recall",
                "action_input": {"query": stripped, "key_facts": dict(mem.key_facts)},
                "observation": {"recalled": recalled, "key_facts": dict(mem.key_facts)},
            }
        )

    for tool_name, tool_input in actions:
        if tool_name == "get_order_details":
            obs = get_order_details(tool_input)
            trace.append(
                {
                    "thought": thought,
                    "action": tool_name,
                    "action_input": tool_input,
                    "observation": obs,
                }
            )
            if "error" in obs:
                order_not_found = True
                break
            context_chunks.append(
                {
                    "source_tag": f"ORDER:{tool_input}",
                    "text": (
                        f"Order {obs['order_id']} in {obs['city']} ({obs['city_tier']}), "
                        f"payment {obs['payment_mode']}, promised {obs['promised_eta_min']} min, "
                        f"actual {obs['actual_delivery_min']} min, delay {obs['delay_min']} min, "
                        f"value INR {obs['order_value_inr']}, tier {obs['membership_level']}."
                    ),
                }
            )
        elif tool_name == "check_delay_compensation":
            obs = check_delay_compensation(tool_input)
            trace.append(
                {
                    "thought": thought,
                    "action": tool_name,
                    "action_input": tool_input,
                    "observation": obs,
                }
            )
            if "error" not in obs:
                context_chunks.append(
                    {
                        "source_tag": obs["policy_id"],
                        "text": (
                            f"Delay compensation for {obs['order_id']}: delay {obs['delay_min']} min, "
                            f"INR {obs['compensation_inr']} under policy {obs['policy_id']}."
                        ),
                    }
                )
        elif tool_name == "predict_refund_risk":
            obs = predict_refund_risk(tool_input)
            trace.append(
                {
                    "thought": thought,
                    "action": tool_name,
                    "action_input": tool_input,
                    "observation": obs,
                }
            )
        elif tool_name == "search_policy":
            obs = search_policy(tool_input, k=3)
            trace.append(
                {
                    "thought": thought,
                    "action": tool_name,
                    "action_input": tool_input,
                    "observation": {
                        "top_ids": [r["policy_id"] for r in obs["results"]],
                        "top_score": obs["results"][0]["score"] if obs["results"] else 0.0,
                    },
                }
            )
            for hit in obs["results"][:1]:
                context_chunks.append({"source_tag": hit["policy_id"], "text": hit["text"]})

    if order_not_found:
        reply = (
            f"I checked order {target_order_id}, but it could not be found in our records. "
            "Please verify the order ID and try again."
        )
        mem.add_ai_turn(reply)
        return {"answer": reply, "trace": trace, "perceived": perceived, "memory": mem}

    buf_view, buf_tokens, dropped = mem.history_for_prompt()
    history_payload = [{"role": t["role"], "content": t["text"]} for t in buf_view]

    if not context_chunks:
        reply = "No policy found for this question."
    else:
        prompt = build_prompt(
            query=stripped,
            chunks=context_chunks,
            history=history_payload,
            sufficient=True,
        )
        reply = mock_llm(prompt)

    mem.add_ai_turn(reply)
    return {
        "answer": reply,
        "trace": trace,
        "perceived": perceived,
        "memory_stats": {
            "buffer_tokens": buf_tokens,
            "dropped_older_turns": dropped,
            "key_facts": dict(mem.key_facts),
        },
    }
