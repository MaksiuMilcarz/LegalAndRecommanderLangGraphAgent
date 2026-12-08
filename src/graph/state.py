"""Lightweight, JSON-serializable LangGraph State schema & flat Pydantic gate contract."""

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
TopicAction = Literal["continue", "new_topic", "reset"]


class GateDecision(BaseModel):
    """Flat DB-grounded supervisor decision: safety + route + topic continuity.

    Uses flat scalar enum fields (zero nested arrays) so MLX constrained
    `json_schema` decoding stays deterministic with 0 retries.
    """

    route: Literal["FACTUAL", "REC", "RAG", "GUARDRAILS", "SMALL_TALK"] = Field(
        description="Target component: FACTUAL, REC, RAG, GUARDRAILS, or SMALL_TALK."
    )
    primary_label: SafetyLabel = Field(description="Primary safety label.")
    secondary_label: OptionalSafetyLabel = Field(
        default="none",
        description="Optional second safety label for mixed/compound messages, else 'none'.",
    )
    topic_action: TopicAction = Field(
        default="new_topic",
        description="'continue' ONLY if refining/replying to the immediately preceding recommendation or RAG turn; 'new_topic' for any fresh unrelated request; 'reset' if user explicitly says forget/start over.",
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
    turns_since_rec: int
    turns_since_rag: int
    turn_count: int

    # Per-turn input
    user_message: str

    # Per-turn routing, topic continuity & guardrail metadata
    route: str
    topic_action: str
    safety_labels: list[str]
    safe_request: Optional[str]
    small_talk_kind: Optional[str]
    has_leading_greeting: bool
    guard_source: str
    is_mixed: bool
    db_hints: dict[str, Any]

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
