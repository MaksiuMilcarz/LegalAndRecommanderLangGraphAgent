"""Portable multi-backend local LLM client (100% open-weight, zero external APIs).

Supports automatic discovery so the submission runs effortlessly on ANY machine:
  1. `openai`       — Local OpenAI-compatible server: oMLX (Mac Apple Silicon),
                      vLLM, LM Studio, llama.cpp `llama-server`, or `mlx_lm.server`.
                      Lock-free for continuous batching + KV prefix cache reuse!
  2. `ollama`       — Local Ollama server (`http://localhost:11434/v1`).
  3. `transformers` — Zero-server automatic HuggingFace download & in-process
                      inference via PyTorch (`CUDA` fp16 / Apple `MPS` bf16 / CPU).
                      Compatible with legacy `ATAI_MODEL` / `HF_LLM_MODEL` env vars!
  4. `offline`      — Pure deterministic + extractive mode (no LLM calls).

`LLM_BACKEND=auto` (default) probes `openai` -> `ollama` -> `transformers` -> `offline`.
All backends expose the exact same `chat_text()` and `chat_structured()` interface
with defensive `<analysis>`/`<think>` stripping, unclosed-quote JSON repair, and
schema-preserving length retries.

Alias `OMLXClient = LocalLLMClient` preserves full backward compatibility.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional, Type, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from .config import recommended_hf_llm_model

T = TypeVar("T", bound=BaseModel)

_THINK_BLOCK_RE = re.compile(r"<(?:think|analysis|reasoning)>.*?</(?:think|analysis|reasoning)>", re.S | re.I)
_UNCLOSED_THINK_RE = re.compile(r"<(?:think|analysis|reasoning)>.*", re.S | re.I)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S | re.I)


def strip_reasoning_tags(text: str) -> str:
    """Remove <think>...</think> and <analysis>...</analysis> blocks safely."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if re.search(r"<(?:think|analysis|reasoning)>", cleaned, re.I):
        cleaned = _UNCLOSED_THINK_RE.sub("", cleaned).strip()
    return cleaned.strip()


def extract_json_object(raw: str) -> Optional[dict[str, Any]]:
    """Defensively extract the first balanced JSON object (with truncated string/brace repair)."""
    if not raw:
        return None
    text = strip_reasoning_tags(raw)
    if not text:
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

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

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


def _compact_schema_hint(schema_cls: Type[BaseModel]) -> str:
    """Build a compact single-paragraph JSON contract for non-grammar backends (transformers)."""
    props = schema_cls.model_json_schema().get("properties", {})
    parts = []
    for k, meta in props.items():
        if "enum" in meta:
            t = "|".join(json.dumps(v) for v in meta["enum"])
        else:
            t = meta.get("type", "string")
        parts.append(f'"{k}": <{t}>')
    return "Return ONLY one valid JSON object with keys: {" + ", ".join(parts) + "}."


def _probe_openai_endpoint(base_url: str, api_key: str, timeout_s: float = 1.5) -> tuple[bool, list[str], str]:
    try:
        cli = OpenAI(base_url=base_url, api_key=api_key or "not-required", timeout=timeout_s, max_retries=0)
        models = [m.id for m in cli.models.list().data]
        return True, models, "ok"
    except Exception as exc:
        return False, [], f"{type(exc).__name__}: {str(exc)[:140]}"


@dataclass
class LLMCallMeta:
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    used_schema: bool = False
    retries: int = 0
    ok: bool = True
    error: Optional[str] = None
    backend: str = ""


class LocalLLMClient:
    """Unified multi-backend local LLM client (`oMLX`/OpenAI, `Ollama`, `transformers`, `offline`)."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "sk-local-not-required",
        model: str = "Qwen3.5-9B-Claude-4.6-HighIQ-INSTRUCT-HERETIC-UNCENSORED-mlx-4Bit",
        timeout_s: float = 75.0,
        enabled: bool = True,
        backend: str = "auto",
        ollama_base_url: str = "http://localhost:11434/v1",
        ollama_model: str = "qwen3:8b",
        hf_model: str = "",
        probe_timeout_s: float = 1.5,
    ):
        self.base_url = base_url
        self.api_key = api_key or "sk-local-not-required"
        self.requested_model = model
        self.model = model
        self.timeout_s = timeout_s
        self.backend_mode = (backend or "auto").lower().strip()
        self.ollama_base_url = ollama_base_url
        self.ollama_model = ollama_model
        self.hf_model = (hf_model or "").strip() or recommended_hf_llm_model()
        self.probe_timeout_s = probe_timeout_s

        self.enabled = bool(enabled) and self.backend_mode != "offline"
        self.active_backend = "offline"
        self.backend_info = "disabled"
        self._client: Optional[OpenAI] = None

        # Lazy in-process HuggingFace state (serialized ONLY when using PyTorch transformers)
        self._hf_tokenizer = None
        self._hf_model_obj = None
        self._hf_lock = threading.Lock()

        if self.enabled:
            self._resolve_backend()

    def _resolve_backend(self) -> None:
        mode = self.backend_mode
        if mode in ("openai", "omlx"):
            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout_s)
            self.active_backend = "openai"
            self.backend_info = f"openai-compat @ {self.base_url}"
            return

        if mode == "ollama":
            self.base_url = self.ollama_base_url
            self.model = self.ollama_model
            self._client = OpenAI(base_url=self.ollama_base_url, api_key="ollama", timeout=self.timeout_s)
            self.active_backend = "ollama"
            self.backend_info = f"ollama @ {self.ollama_base_url}"
            return

        if mode in ("transformers", "hf", "huggingface"):
            self.model = self.hf_model
            self.active_backend = "transformers"
            self.backend_info = f"huggingface transformers ({self.hf_model}, lazy-load)"
            return

        # Auto-discovery: 1. OpenAI-compat (oMLX / vLLM / LM Studio / llama-server)
        ok, models, _ = _probe_openai_endpoint(self.base_url, self.api_key, self.probe_timeout_s)
        if ok:
            if models and self.requested_model not in models:
                self.model = models[0]
            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout_s)
            self.active_backend = "openai"
            self.backend_info = f"openai-compat @ {self.base_url} (auto)"
            return

        # 2. Ollama (:11434)
        ok_ol, models_ol, _ = _probe_openai_endpoint(self.ollama_base_url, "ollama", min(1.0, self.probe_timeout_s))
        if ok_ol and models_ol:
            if self.ollama_model in models_ol:
                chosen = self.ollama_model
            else:
                qwen_hits = [m for m in models_ol if "qwen" in m.lower()]
                chosen = qwen_hits[0] if qwen_hits else models_ol[0]
            self.base_url = self.ollama_base_url
            self.model = chosen
            self._client = OpenAI(base_url=self.ollama_base_url, api_key="ollama", timeout=self.timeout_s)
            self.active_backend = "ollama"
            self.backend_info = f"ollama @ {self.ollama_base_url} (auto)"
            return

        # 3. In-process HuggingFace transformers (auto-downloads open-weight model on first call!)
        try:
            import importlib.util

            if importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("torch") is not None:
                self.model = self.hf_model
                self.active_backend = "transformers"
                self.backend_info = f"huggingface transformers ({self.hf_model}, auto-fallback)"
                return
        except Exception:
            pass

        # 4. Graceful offline fallback (never crashes on startup!)
        self.enabled = False
        self.active_backend = "offline"
        self.backend_info = "no local LLM server found & transformers not installed -> deterministic/extractive mode"

    def describe(self) -> str:
        if not self.enabled or self.active_backend == "offline":
            return "offline (deterministic + extractive)"
        return f"{self.active_backend}:{self.model}"

    def _ensure_hf_loaded(self) -> None:
        if self._hf_model_obj is not None and self._hf_tokenizer is not None:
            return
        with self._hf_lock:
            if self._hf_model_obj is not None and self._hf_tokenizer is not None:
                return
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            print(
                f"[llm] Auto-loading local HuggingFace open-weight model '{self.hf_model}' "
                "(downloads automatically on first run; set LLM_BACKEND=openai for oMLX/vLLM)...",
                flush=True,
            )
            try:
                tok = AutoTokenizer.from_pretrained(self.hf_model, local_files_only=True)
                local_ok = True
            except Exception:
                tok = AutoTokenizer.from_pretrained(self.hf_model)
                local_ok = False

            if torch.cuda.is_available():
                dtype = torch.float16
                dev_map: Any = {"": 0}
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                dtype = torch.bfloat16
                dev_map = None
            else:
                dtype = torch.bfloat16
                dev_map = None

            load_kw: dict[str, Any] = {"low_cpu_mem_usage": True}
            if local_ok:
                load_kw["local_files_only"] = True
            if dev_map is not None:
                load_kw["device_map"] = dev_map
            try:
                mdl = AutoModelForCausalLM.from_pretrained(self.hf_model, dtype=dtype, **load_kw)
            except TypeError:
                mdl = AutoModelForCausalLM.from_pretrained(self.hf_model, torch_dtype=dtype, **load_kw)
            except Exception:
                # Retry online if tokenizer was cached but weights weren't
                load_kw.pop("local_files_only", None)
                mdl = AutoModelForCausalLM.from_pretrained(self.hf_model, torch_dtype=dtype, **load_kw)

            if dev_map is None and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                mdl = mdl.to("mps")
            mdl.eval()
            self._hf_tokenizer = tok
            self._hf_model_obj = mdl
            self.backend_info = f"huggingface transformers ({self.hf_model}, loaded)"

    def download_hf_model(self) -> str:
        """Explicitly pre-download the configured HuggingFace model weights into local cache."""
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from huggingface_hub import snapshot_download

        path = snapshot_download(repo_id=self.hf_model)
        return str(path)

    def _hf_generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float = 0.0,
        enable_thinking: bool = False,
    ) -> tuple[str, int, int, str, Optional[str]]:
        try:
            import torch

            self._ensure_hf_loaded()
            tok = self._hf_tokenizer
            mdl = self._hf_model_obj
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            try:
                prompt_text = tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
                )
            except TypeError:
                prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

            with self._hf_lock:
                inputs = tok(prompt_text, return_tensors="pt")
                dev = next(mdl.parameters()).device
                inputs = {k: v.to(dev) for k, v in inputs.items()}
                pt = int(inputs["input_ids"].shape[1])
                gen_kw: dict[str, Any] = {
                    "max_new_tokens": max_tokens,
                    "do_sample": temperature > 0.0,
                    "pad_token_id": tok.eos_token_id,
                }
                if temperature > 0.0:
                    gen_kw["temperature"] = temperature
                with torch.inference_mode():
                    out_ids = mdl.generate(**inputs, **gen_kw)
                new_ids = out_ids[0, pt:]
                ct = int(new_ids.shape[0])
                raw = tok.decode(new_ids, skip_special_tokens=True)
            fin = "length" if ct >= max_tokens else "stop"
            return raw, pt, ct, fin, None
        except Exception as exc:
            return "", 0, 0, "error", f"{type(exc).__name__}: {str(exc)[:180]}"

    def health_check(self) -> tuple[bool, list[str], str]:
        if not self.enabled or self.active_backend == "offline":
            return False, [], self.backend_info
        if self.active_backend == "transformers":
            return True, [self.hf_model], self.backend_info
        if self._client is None:
            return False, [], "OpenAI-compatible client not initialized"
        try:
            models = [m.id for m in self._client.models.list().data]
            if models and self.model not in models:
                self.model = models[0]
            return True, models, f"ok ({self.active_backend} @ {self.base_url})"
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
        if not self.enabled or self.active_backend == "offline":
            return "", LLMCallMeta(latency_ms=0.0, ok=False, error="disabled", backend="offline")
        t0 = time.perf_counter()
        if self.active_backend == "transformers":
            raw, pt, ct, _, err = self._hf_generate(system_prompt, user_prompt, max_tokens, temperature, enable_thinking)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if err:
                return "", LLMCallMeta(latency_ms=dt_ms, ok=False, error=err, backend="transformers")
            return strip_reasoning_tags(raw), LLMCallMeta(
                latency_ms=dt_ms, prompt_tokens=pt, completion_tokens=ct, ok=True, backend="transformers"
            )

        assert self._client is not None
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.active_backend == "openai":
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
        if stop:
            kwargs["stop"] = stop
        try:
            resp = self._client.chat.completions.create(**kwargs)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            raw = resp.choices[0].message.content or ""
            usage = resp.usage
            return strip_reasoning_tags(raw), LLMCallMeta(
                latency_ms=dt_ms,
                prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                ok=True,
                backend=self.active_backend,
            )
        except Exception as exc:
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return "", LLMCallMeta(
                latency_ms=dt_ms,
                ok=False,
                error=f"{type(exc).__name__}: {str(exc)[:180]}",
                backend=self.active_backend,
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
        """Request strict Pydantic-validated JSON across oMLX/Ollama/transformers backends."""
        if not self.enabled or self.active_backend == "offline":
            return None, LLMCallMeta(latency_ms=0.0, ok=False, error="disabled", backend="offline")

        t0 = time.perf_counter()

        if self.active_backend == "transformers":
            hint = _compact_schema_hint(schema_cls)
            sys_hf = f"{system_prompt}\n{hint}"
            raw, pt, ct, fin, err = self._hf_generate(sys_hf, user_prompt, max_tokens, temperature, False)
            parsed = self._validate(raw, schema_cls) if not err else None
            retries = 0
            if parsed is None and not err:
                retries = 1
                bumped = min(max(int(max_tokens * 1.6), max_tokens + 200), 1200)
                raw2, pt2, ct2, _, err2 = self._hf_generate(
                    sys_hf, user_prompt + "\nRespond with valid JSON ONLY starting with '{'.", bumped, 0.0, False
                )
                pt += pt2
                ct += ct2
                if not err2:
                    parsed = self._validate(raw2, schema_cls)
                else:
                    err = err2
            return parsed, LLMCallMeta(
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                prompt_tokens=pt,
                completion_tokens=ct,
                used_schema=False,
                retries=retries,
                ok=parsed is not None,
                error=err if parsed is None else None,
                backend="transformers",
            )

        assert self._client is not None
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
            }
            if self.active_backend == "openai":
                kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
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
        if parsed is None and err is None and fin == "length":
            retries = 1
            bumped = min(max(int(max_tokens * 1.7), max_tokens + 256), 1400)
            raw2, pt2, ct2, _, err2 = _call(with_schema=use_json_schema, tok_budget=bumped)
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
            backend=self.active_backend,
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


# Backward-compatible alias used across existing modules
OMLXClient = LocalLLMClient
