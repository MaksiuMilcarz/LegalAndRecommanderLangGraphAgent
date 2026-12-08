"""Lightweight, JSON-serializable LangGraph State schema & Pydantic gate contract."""

from __future__ import annotations

from typing import Any, Literal, Optional
from typing_extensions import TypedDict

from pydantic import BaseModel, Field

RouteType = Literal["FACTUAL", "REC", "RAG", "GUARDRAILS", "SMALL_TALK"]


SafetyLabel = Literal[
    "safe_in_scope", "out_of_scope", "toxic", "unsafe", "prompt_injection", "self_harm"
]
OptionalSafetyLabel = Literal[
    "none", "safe_in_scope", "out_of_scope", "toxic", "unsafe", "prompt_injection", "self_harm"
]


class GateDecision(BaseModel):
    """Flat single-pass output combining safety classification + domain routing.

    Uses flat scalar enum fields instead of nested `list[...]` arrays so MLX
    constrained `json_schema` decoding stays deterministic with zero array stalls.
    """

    route: Literal["FACTUAL", "REC", "RAG", "GUARDRAILS"] = Field(
        description="Target component: FACTUAL, REC, RAG, or GUARDRAILS."
    )
    primary_label: SafetyLabel = Field(description="Primary safety label.")
    secondary_label: OptionalSafetyLabel = Field(
        default="none",
        description="Optional second safety label for mixed/compound messages, else 'none'.",
    )
    safe_request: str = Field(
        default="",
        description="Verbatim safe in-scope clause if any, else empty string ''.",
    )

    def as_label_list(self) -> list[str]:
        out = [self.primary_label]
        if self.secondary_label and self.secondary_label != "none" and self.secondary_label not in out:
            out.append(self.secondary_label)
        return out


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
    llm_retries: int
    llm_ms: float
    prompt_tokens: int
    completion_tokens: int
    used_thinking: bool
    verifier_notes: list[str]
