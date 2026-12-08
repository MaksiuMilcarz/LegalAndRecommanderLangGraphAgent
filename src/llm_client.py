"""Deterministic local open-weight LLM client (100% local, zero external APIs).

Selection order for `backend="auto"` (strictly deterministic, no fuzzy guessing):
  1. `openai`       — Local `oMLX` (or vLLM / llama-server) at `LLM_BASE_URL`
                      (`http://localhost:8000/v1`, fast 1.0 s probe). Lock-free for
                      continuous batching & strict `json_schema` decoding!
  2. `mlx`          — On Apple Silicon (`macOS arm64`) when `mlx-lm` is installed:
                      loads `mlx-community/Qwen3.5-9B-4bit` (~6.0 GB, native 4-bit MLX).
  3. `transformers` — Exact `old/main.py` HuggingFace loading pattern:
                      loads `Qwen/Qwen3.5-9B` (official post-trained Instruct checkpoint)
                      with **4-bit NF4 `BitsAndBytesConfig`** on CUDA GPUs (~6 GB VRAM)
                      or `bfloat16`/`float16` (`device_map={"": 0}` on CUDA else `"auto"`,
                      `apply_chat_template(..., enable_thinking=False)`, `do_sample=False`).
  4. `offline`      — Deterministic + extractive fallback if no runtime is available.

Explicit `--backend ollama` is also supported when requested explicitly.
Legacy `ATAI_MODEL` env var overrides the fallback model verbatim.
Alias `OMLXClient = LocalLLMClient` maintains full backward compatibility.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional, Type, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from .config import (
    DEFAULT_HF_FALLBACK_MODEL,
    DEFAULT_MLX_FALLBACK_MODEL,
    DEFAULT_OMLX_MODEL,
    is_apple_silicon,
)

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
    text = strip_reasoning_tags(raw) or raw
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
        depth, in_str, esc = 0, False, False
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
                        try:
                            obj = json.loads(text[start : i + 1])
                            if isinstance(obj, dict):
                                return obj
                        except json.JSONDecodeError:
                            break
        start = text.find("{", start + 1)

    # Truncated JSON closing repair (handles unclosed quotes + unclosed braces)
    first = text.find("{")
    if first != -1:
        tail = text[first:].strip()
        depth, in_str, esc = 0, False, False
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
    """Compact single-line JSON contract for in-process backends (MLX / transformers)."""
    props = schema_cls.model_json_schema().get("properties", {})
    parts = []
    for k, meta in props.items():
        if "enum" in meta:
            t = "|".join(json.dumps(v) for v in meta["enum"])
        elif "anyOf" in meta:
            opts = [
                ("|".join(json.dumps(v) for v in o["enum"]) if "enum" in o else o.get("type", "string"))
                for o in meta["anyOf"]
            ]
            t = "|".join(opts)
        elif meta.get("type") == "array":
            item_t = meta.get("items", {}).get("type", "string")
            t = f"array<{item_t}>"
        else:
            t = meta.get("type", "string")
        parts.append(f'"{k}": <{t}>')
    return "Return ONLY one valid JSON object starting with '{' with exact keys: {" + ", ".join(parts) + "}."


def _probe_openai_endpoint(base_url: str, api_key: str, timeout_s: float = 1.0) -> tuple[bool, list[str], str]:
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
    """Deterministic multi-backend local LLM client (`oMLX` -> `mlx` 4-bit / `transformers` 4-bit -> `offline`)."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "sk-local-not-required",
        model: str = DEFAULT_OMLX_MODEL,
        timeout_s: float = 75.0,
        enabled: bool = True,
        backend: str = "auto",
        mlx_model: str = DEFAULT_MLX_FALLBACK_MODEL,
        hf_model: str = "",
        hf_load_in_4bit: bool = True,
        ollama_base_url: str = "http://localhost:11434/v1",
        ollama_model: str = "qwen3.5:9b",
        probe_timeout_s: float = 1.0,
    ):
        self.base_url = base_url
        self.api_key = api_key or "sk-local-not-required"
        self.requested_model = model
        self.model = model
        self.timeout_s = timeout_s
        self.backend_mode = (backend or "auto").lower().strip()
        self.mlx_model = (mlx_model or DEFAULT_MLX_FALLBACK_MODEL).strip()
        self.hf_override = (hf_model or "").strip()
        self.hf_model = self.hf_override or DEFAULT_HF_FALLBACK_MODEL
        self.hf_load_in_4bit = bool(hf_load_in_4bit)
        self.ollama_base_url = ollama_base_url
        self.ollama_model = ollama_model
        self.probe_timeout_s = probe_timeout_s

        self.enabled = bool(enabled) and self.backend_mode != "offline"
        self.active_backend = "offline"
        self.backend_info = "disabled"
        self._client: Optional[OpenAI] = None

        # Lazy in-process model state (serialized ONLY for local MLX / PyTorch calls)
        self._local_lock = threading.Lock()
        self._mlx_model_obj = None
        self._mlx_processor = None
        self._hf_tokenizer = None
        self._hf_model_obj = None

        if self.enabled:
            self._resolve_backend()

    def _resolve_backend(self) -> None:
        mode = self.backend_mode

        if mode in ("openai", "omlx"):
            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout_s)
            self.active_backend = "openai"
            self.backend_info = f"oMLX/OpenAI @ {self.base_url}"
            return

        if mode == "mlx":
            chosen = self.hf_override if (self.hf_override and "mlx" in self.hf_override.lower()) else self.mlx_model
            self.mlx_model = chosen
            self.model = chosen
            self.active_backend = "mlx"
            self.backend_info = f"mlx 4-bit ({chosen}, lazy-load)"
            return

        if mode in ("transformers", "hf", "huggingface"):
            self.model = self.hf_model
            self.active_backend = "transformers"
            self.backend_info = f"transformers ({self.hf_model}, 4bit_cuda={self.hf_load_in_4bit}, lazy-load)"
            return

        if mode == "ollama":
            self.base_url = self.ollama_base_url
            self.model = self.ollama_model
            self._client = OpenAI(base_url=self.ollama_base_url, api_key="ollama", timeout=self.timeout_s)
            self.active_backend = "ollama"
            self.backend_info = f"ollama @ {self.ollama_base_url}"
            return

        # --- Deterministic `auto` resolution ---
        # 1. Fast probe to oMLX / OpenAI-compatible local server (always preferred when running!)
        ok, models, _ = _probe_openai_endpoint(self.base_url, self.api_key, self.probe_timeout_s)
        if ok:
            if models and self.requested_model not in models:
                self.model = models[0]
            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout_s)
            self.active_backend = "openai"
            self.backend_info = f"oMLX/OpenAI @ {self.base_url} (auto)"
            return

        # 2. Apple Silicon native 4-bit MLX fallback (exact constant DEFAULT_MLX_FALLBACK_MODEL)
        has_mlx_pkg = (
            importlib.util.find_spec("mlx_lm") is not None
            or importlib.util.find_spec("mlx_vlm") is not None
        )
        explicit_non_mlx = bool(self.hf_override) and ("mlx" not in self.hf_override.lower())
        if is_apple_silicon() and not explicit_non_mlx and has_mlx_pkg:
            chosen = self.hf_override or self.mlx_model
            self.mlx_model = chosen
            self.model = chosen
            self.active_backend = "mlx"
            self.backend_info = f"mlx 4-bit ({chosen}, deterministic fallback)"
            return

        # 3. Standard HuggingFace transformers fallback (exact old/main.py pattern + 4-bit NF4 on CUDA)
        if importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("torch") is not None:
            self.model = self.hf_model
            self.active_backend = "transformers"
            self.backend_info = f"transformers ({self.hf_model}, 4bit_cuda={self.hf_load_in_4bit}, deterministic fallback)"
            return

        # 4. Graceful offline fallback
        self.enabled = False
        self.active_backend = "offline"
        self.backend_info = "oMLX unreachable and neither mlx-lm nor transformers installed -> offline mode"

    def describe(self) -> str:
        if not self.enabled or self.active_backend == "offline":
            return "offline (deterministic + extractive)"
        return f"{self.active_backend}:{self.model}"

    def warmup(self) -> float:
        """Eagerly load in-process fallback model weights (no-op for remote oMLX/offline)."""
        t0 = time.perf_counter()
        if self.active_backend == "mlx":
            self._ensure_mlx_loaded()
        elif self.active_backend == "transformers":
            self._ensure_hf_loaded()
        return round(time.perf_counter() - t0, 2)

    def download_fallback_model(self) -> str:
        """Pre-download the active deterministic fallback weights into local HuggingFace cache."""
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from huggingface_hub import snapshot_download

        repo = self.mlx_model if self.active_backend == "mlx" else self.hf_model
        return str(snapshot_download(repo_id=repo))

    # Backward-compatible alias
    download_hf_model = download_fallback_model

    # ------------------------------------------------- Native MLX 4-bit backend (mlx-lm primary, mlx-vlm fallback)
    def _ensure_mlx_loaded(self) -> None:
        if self._mlx_model_obj is not None and self._mlx_processor is not None:
            return
        with self._local_lock:
            if self._mlx_model_obj is not None and self._mlx_processor is not None:
                return
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            print(f"[llm] Loading deterministic Apple Silicon 4-bit MLX model: {self.mlx_model}...", flush=True)
            t0 = time.perf_counter()
            if importlib.util.find_spec("mlx_lm") is not None:
                from mlx_lm import load as mlx_load

                mdl, tok = mlx_load(self.mlx_model)
                self._mlx_lib = "mlx_lm"
                self._mlx_model_obj = mdl
                self._mlx_processor = tok
            else:
                from mlx_vlm import load as mlx_load

                mdl, proc = mlx_load(self.mlx_model)
                self._mlx_lib = "mlx_vlm"
                self._mlx_model_obj = mdl
                self._mlx_processor = proc
            self.backend_info = f"{self._mlx_lib} 4-bit ({self.mlx_model}, loaded in {time.perf_counter() - t0:.1f}s)"

    def _mlx_generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float = 0.0,
        enable_thinking: bool = False,
    ) -> tuple[str, int, int, str, Optional[str]]:
        try:
            self._ensure_mlx_loaded()
            proc = self._mlx_processor
            tok = getattr(proc, "tokenizer", proc)
            msgs = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            try:
                prompt_text = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
                )
            except TypeError:
                prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

            with self._local_lock:
                if getattr(self, "_mlx_lib", "mlx_lm") == "mlx_lm":
                    from mlx_lm import generate as mlx_generate
                    from mlx_lm.sample_utils import make_sampler

                    sampler = make_sampler(temp=float(temperature))
                    res = mlx_generate(
                        self._mlx_model_obj,
                        proc,
                        prompt=prompt_text,
                        max_tokens=max_tokens,
                        sampler=sampler,
                        verbose=False,
                    )
                else:
                    from mlx_vlm import generate as mlx_generate

                    res = mlx_generate(
                        self._mlx_model_obj,
                        proc,
                        prompt=prompt_text,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        verbose=False,
                    )
            if isinstance(res, str):
                raw = res
                pt = len(tok.encode(prompt_text)) if hasattr(tok, "encode") else 0
                ct = len(tok.encode(raw)) if hasattr(tok, "encode") else 0
            else:
                raw = getattr(res, "text", str(res))
                pt = int(getattr(res, "prompt_tokens", 0) or 0)
                ct = int(getattr(res, "generation_tokens", 0) or 0)
            fin = "length" if ct >= max_tokens and max_tokens > 0 else "stop"
            return raw, pt, ct, fin, None
        except Exception as exc:
            return "", 0, 0, "error", f"{type(exc).__name__}: {str(exc)[:180]}"

    # ------------------------------------------------- HuggingFace transformers backend (exact old/main.py pattern!)
    def _ensure_hf_loaded(self) -> None:
        if self._hf_model_obj is not None and self._hf_tokenizer is not None:
            return
        with self._local_lock:
            if self._hf_model_obj is not None and self._hf_tokenizer is not None:
                return
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            print(f"[llm] Initializing deterministic HuggingFace model: {self.hf_model}...", flush=True)
            t0 = time.perf_counter()
            tok = AutoTokenizer.from_pretrained(self.hf_model)
            has_cuda = torch.cuda.is_available()
            dtype = torch.float16 if has_cuda else torch.bfloat16

            load_kw: dict[str, Any] = {
                "low_cpu_mem_usage": True,
                "device_map": {"": 0} if has_cuda else "auto",
            }
            # On CUDA with bitsandbytes installed, automatically quantize Qwen3.5-9B to 4-bit NF4 (~6 GB VRAM!)
            used_4bit = False
            if self.hf_load_in_4bit and has_cuda and importlib.util.find_spec("bitsandbytes") is not None:
                try:
                    from transformers import BitsAndBytesConfig

                    load_kw["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                        bnb_4bit_use_double_quant=True,
                    )
                    used_4bit = True
                except Exception:
                    pass
            if not used_4bit:
                load_kw["dtype"] = dtype

            # Exact old/main.py loader, with graceful fallback if Qwen3.5 multimodal class or torch_dtype is required
            mdl = None
            last_exc: Optional[Exception] = None
            for loader_cls in (AutoModelForCausalLM,):
                try:
                    mdl = loader_cls.from_pretrained(self.hf_model, **load_kw)
                    break
                except TypeError as te:
                    if "dtype" in load_kw:
                        kw2 = {**load_kw, "torch_dtype": load_kw.pop("dtype")}
                        mdl = loader_cls.from_pretrained(self.hf_model, **kw2)
                        break
                    last_exc = te
                except Exception as exc:
                    last_exc = exc
            if mdl is None:
                # Fallback for transformers 5.x unified multimodal checkpoints (Qwen3.5-9B)
                for attr in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
                    cls = getattr(__import__("transformers", fromlist=[attr]), attr, None)
                    if cls is not None:
                        try:
                            mdl = cls.from_pretrained(self.hf_model, **load_kw)
                            break
                        except Exception as exc:
                            last_exc = exc
            if mdl is None and last_exc is not None:
                raise last_exc

            mdl.eval()
            self._hf_tokenizer = tok
            self._hf_model_obj = mdl
            qtag = "nf4-4bit" if used_4bit else str(dtype).replace("torch.", "")
            self.backend_info = f"transformers ({self.hf_model}, {qtag}, loaded in {time.perf_counter() - t0:.1f}s)"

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
            msgs = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            # Exact old/main.py chat template call
            try:
                text = tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
                )
            except TypeError:
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

            with self._local_lock:
                dev = getattr(mdl, "device", None) or next(mdl.parameters()).device
                inputs = tok(text, return_tensors="pt").to(dev)
                pt = int(inputs.input_ids.shape[1])
                gen_kw: dict[str, Any] = {
                    "max_new_tokens": max_tokens,
                    "do_sample": temperature > 0.0,
                }
                if tok.eos_token_id is not None:
                    gen_kw["pad_token_id"] = tok.eos_token_id
                if temperature > 0.0:
                    gen_kw["temperature"] = temperature
                with torch.inference_mode():
                    out = mdl.generate(**inputs, **gen_kw)
                new_ids = out[0][pt:]
                ct = int(new_ids.shape[0])
                raw = tok.decode(new_ids, skip_special_tokens=True)
            fin = "length" if ct >= max_tokens and max_tokens > 0 else "stop"
            return raw, pt, ct, fin, None
        except Exception as exc:
            return "", 0, 0, "error", f"{type(exc).__name__}: {str(exc)[:180]}"

    # ------------------------------------------------- Public unified API
    def health_check(self) -> tuple[bool, list[str], str]:
        if not self.enabled or self.active_backend == "offline":
            return False, [], self.backend_info
        if self.active_backend in ("mlx", "transformers"):
            return True, [self.model], self.backend_info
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
        if self.active_backend in ("mlx", "transformers"):
            gen_fn = self._mlx_generate if self.active_backend == "mlx" else self._hf_generate
            raw, pt, ct, _, err = gen_fn(system_prompt, user_prompt, max_tokens, temperature, enable_thinking)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if err:
                return "", LLMCallMeta(latency_ms=dt_ms, ok=False, error=err, backend=self.active_backend)
            return strip_reasoning_tags(raw), LLMCallMeta(
                latency_ms=dt_ms, prompt_tokens=pt, completion_tokens=ct, ok=True, backend=self.active_backend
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
            return "", LLMCallMeta(
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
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
        """Request strict Pydantic-validated JSON across oMLX / MLX 4-bit / transformers / Ollama."""
        if not self.enabled or self.active_backend == "offline":
            return None, LLMCallMeta(latency_ms=0.0, ok=False, error="disabled", backend="offline")

        t0 = time.perf_counter()

        if self.active_backend in ("mlx", "transformers"):
            gen_fn = self._mlx_generate if self.active_backend == "mlx" else self._hf_generate
            sys_local = f"{system_prompt}\n{_compact_schema_hint(schema_cls)}"
            raw, pt, ct, fin, err = gen_fn(sys_local, user_prompt, max_tokens, temperature, False)
            parsed = self._validate(raw, schema_cls) if not err else None
            retries = 0
            if parsed is None and not err:
                retries = 1
                bumped = min(max(int(max_tokens * 1.6), max_tokens + 220), 1400)
                raw2, pt2, ct2, _, err2 = gen_fn(
                    sys_local,
                    user_prompt + "\nOutput ONLY one valid JSON object starting with '{' (no <analysis> or prose).",
                    bumped,
                    0.0,
                    False,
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
                backend=self.active_backend,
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

        return parsed, LLMCallMeta(
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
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


OMLXClient = LocalLLMClient
