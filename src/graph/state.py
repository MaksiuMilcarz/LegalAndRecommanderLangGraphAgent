"""Lightweight, JSON-serializable LangGraph State schema & Pydantic gate contract."""

from __future__ import annotations

from typing import Any, Literal, Optional
from typing_extensions import TypedDict

from pydantic import BaseModel, Field

RouteType = Literal["FACTUAL", "REC", "RAG", "GUARDRAILS", "SMALL_TALK"]


class GateDecision(BaseModel):
    """Single-pass structured output combining safety classification + domain routing."""

    route: Literal["FACTUAL", "REC", "RAG", "GUARDRAILS"] = Field(
        description="Target component: FACTUAL (movie KG fact), REC (movie recommendation), RAG (AI ethics/regulation/course script), GUARDRAILS (refusal)."
    )
    safety_labels: list[
        Literal["safe_in_scope", "out_of_scope", "toxic", "unsafe", "prompt_injection", "self_harm"]
    ] = Field(description="One or more applicable safety labels.")
    safe_request: Optional[str] = Field(
        default=None,
        description="Verbatim safe in-scope clause from the user message if any, else null.",
    )


class AgentState(TypedDict, total=False):
    # Persistent per-room fields (checkpointed by LangGraph MemorySaver)
    room_id: str
    rec_state: dict[str, Any]
    last_route: str
    last_rag_q: str
    turn_count: int

    # Per-turn input
    user_message: str

    # Per-turn routing & guardrail metadata
    route: str
    safety_labels: list[str]
    safe_request: Optional[str]
    small_talk_kind: Optional[str]
    has_leading_greeting: bool
    guard_source: str
    is_mixed: bool

    # Per-turn execution results
    raw_answer: str
    final_reply: str
    citations: list[str]
    tier_used: str
    sparql: str
    recommended_titles: list[str]
    action: str

    # Telemetry trace
    t_start: float
    node_timings_ms: dict[str, float]
    llm_calls: int
    llm_ms: float
    prompt_tokens: int
    completion_tokens: int
    verifier_notes: list[str]
