"""Thread-safe OpenAI-compatible client tailored for local oMLX + Qwen3.5-9B.

Key design choices grounded in the oMLX Spike:
  - Static system prompt prefixes stay untouched across calls to maximize
    oMLX paged RAM+SSD KV prefix cache hits.
  - Claude-distilled Qwen3.5 fine-tunes emit <analysis>...</analysis> blocks
    in addition to <think>...</think>; both are stripped defensively.
  - Supports native OpenAI json_schema structured output with robust fallback
    parsing/repair (handles fenced JSON and occasional grammar quirks).
  - Never holds a global inference lock so oMLX continuous batching serves
    concurrent chatrooms and parallel RAG extractors simultaneously.
  - Collects per-call latency and token usage telemetry.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Optional, Type, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

_THINK_BLOCK_RE = re.compile(r"<(?:think|analysis|reasoning)>.*?</(?:think|analysis|reasoning)>", re.S | re.I)
_UNCLOSED_THINK_RE = re.compile(r"<(?:think|analysis|reasoning)>.*", re.S | re.I)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S | re.I)


def strip_reasoning_tags(text: str) -> str:
    """Remove <think>...</think> and <analysis>...</analysis> blocks safely."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    # If output truncated inside an unclosed <analysis>/<think> tag, drop trailing tag text
    if re.search(r"<(?:think|analysis|reasoning)>", cleaned, re.I):
        before = _UNCLOSED_THINK_RE.sub("", cleaned).strip()
        cleaned = before
    return cleaned.strip()


def extract_json_object(raw: str) -> Optional[dict[str, Any]]:
    """Defensively extract the first balanced JSON object from raw model text."""
    if not raw:
        return None
    text = strip_reasoning_tags(raw)
    if not text:
        # Check if a JSON object exists inside the original text as last resort
        text = raw
    m_fence = _CODE_FENCE_RE.search(text)
    if m_fence:
        candidate = m_fence.group(1).strip()
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            text = candidate

    # Direct load attempt
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Balanced brace scan (ignores braces inside strings)
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        snippet = text[start : i + 1]
                        try:
                            obj = json.loads(snippet)
                            if isinstance(obj, dict):
                                return obj
                        except json.JSONDecodeError:
                            break
        start = text.find("{", start + 1)

    # Truncated JSON closing repair (handles both unclosed quotes and unclosed braces)
    first = text.find("{")
    if first != -1:
        tail = text[first:].strip()
        in_str = False
        esc = False
        depth = 0
        for ch in tail:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
        repaired = tail
        if in_str:
            if esc:
                repaired = repaired[:-1]
            repaired += '"'
        repaired = repaired.rstrip().rstrip(",")
        if 0 < depth <= 3:
            try:
                obj = json.loads(repaired + ("}" * depth))
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
    return None


@dataclass
class LLMCallMeta:
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    used_schema: bool = False
    retries: int = 0
    ok: bool = True
    error: Optional[str] = None


class OMLXClient:
    """Thin, lock-free OpenAI-compatible client for oMLX continuous batching."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 45.0,
        enabled: bool = True,
    ):
        self.base_url = base_url
        self.model = model
        self.timeout_s = timeout_s
        self.enabled = enabled
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s) if enabled else None

    def health_check(self) -> tuple[bool, list[str], str]:
        if not self.enabled or self._client is None:
            return False, [], "LLM client disabled"
        try:
            models = [m.id for m in self._client.models.list().data]
            return True, models, "ok"
        except Exception as exc:
            return False, [], f"{type(exc).__name__}: {str(exc)[:180]}"

    def chat_text(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 320,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        stop: Optional[list[str]] = None,
    ) -> tuple[str, LLMCallMeta]:
        if not self.enabled or self._client is None:
            return "", LLMCallMeta(latency_ms=0.0, ok=False, error="disabled")
        t0 = time.perf_counter()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": enable_thinking}},
        }
        if stop:
            kwargs["stop"] = stop
        try:
            resp = self._client.chat.completions.create(**kwargs)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            raw = resp.choices[0].message.content or ""
            usage = resp.usage
            cleaned = strip_reasoning_tags(raw)
            return cleaned, LLMCallMeta(
                latency_ms=round(dt_ms, 1),
                prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                ok=True,
            )
        except Exception as exc:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return "", LLMCallMeta(
                latency_ms=round(dt_ms, 1),
                ok=False,
                error=f"{type(exc).__name__}: {str(exc)[:180]}",
            )

    def chat_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_cls: Type[T],
        max_tokens: int = 192,
        temperature: float = 0.0,
        use_json_schema: bool = True,
    ) -> tuple[Optional[T], LLMCallMeta]:
        """Request strict Pydantic-validated JSON via oMLX json_schema, falling back cleanly."""
        if not self.enabled or self._client is None:
            return None, LLMCallMeta(latency_ms=0.0, ok=False, error="disabled")

        t0 = time.perf_counter()
        schema_body = schema_cls.model_json_schema()
        schema_body.setdefault("additionalProperties", False)

        def _call(with_schema: bool, tok_budget: int) -> tuple[str, int, int, str, Optional[str]]:
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": tok_budget,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            }
            if with_schema:
                kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_cls.__name__,
                        "strict": True,
                        "schema": schema_body,
                    },
                }
            try:
                resp = self._client.chat.completions.create(**kwargs)
                choice = resp.choices[0]
                raw = choice.message.content or ""
                fin = str(getattr(choice, "finish_reason", "") or "")
                usage = resp.usage
                return (
                    raw,
                    int(getattr(usage, "prompt_tokens", 0) or 0),
                    int(getattr(usage, "completion_tokens", 0) or 0),
                    fin,
                    None,
                )
            except Exception as exc:
                return "", 0, 0, "error", f"{type(exc).__name__}: {str(exc)[:180]}"

        raw, pt, ct, fin, err = _call(with_schema=use_json_schema, tok_budget=max_tokens)
        used = use_json_schema
        retries = 0
        parsed = self._validate(raw, schema_cls) if not err else None

        # Smart retry: if truncated by max_tokens, KEEP json_schema and raise budget
        # (dropping json_schema causes Claude-distilled Qwen3.5 to spend budget on <analysis> tags!)
        if parsed is None and err is None and fin == "length":
            retries = 1
            bumped = min(max(int(max_tokens * 1.7), max_tokens + 256), 1400)
            raw2, pt2, ct2, fin2, err2 = _call(with_schema=use_json_schema, tok_budget=bumped)
            pt += pt2
            ct += ct2
            if not err2:
                parsed = self._validate(raw2, schema_cls)
            else:
                err = err2
        elif parsed is None and use_json_schema and (err is None or "400" in err or "response_format" in err):
            retries = 1
            bumped = min(max(max_tokens + 192, int(max_tokens * 1.4)), 1200)
            raw2, pt2, ct2, _, err2 = _call(with_schema=False, tok_budget=bumped)
            pt += pt2
            ct += ct2
            used = False
            if not err2:
                parsed = self._validate(raw2, schema_cls)
            else:
                err = err2

        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return parsed, LLMCallMeta(
            latency_ms=dt_ms,
            prompt_tokens=pt,
            completion_tokens=ct,
            used_schema=used,
            retries=retries,
            ok=parsed is not None,
            error=err if parsed is None else None,
        )

    @staticmethod
    def _validate(raw: str, schema_cls: Type[T]) -> Optional[T]:
        data = extract_json_object(raw)
        if data is None:
            return None
        try:
            return schema_cls.model_validate(data)
        except ValidationError:
            return None
