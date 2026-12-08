"""Centralized, environment-driven configuration with deterministic model defaults.

Deterministic local LLM selection (`LLM_BACKEND=auto`, default):
  1. Local `oMLX` / OpenAI-compatible server at `LLM_BASE_URL` (`http://localhost:8000/v1`).
     If reachable within `1.0 s`, always used (fastest, lock-free continuous batching).
  2. Otherwise, deterministic 4-bit post-trained Instruct fallback (NO random port probing
     and NO RAM-size guessing — matches `old/main.py`'s `ATAI_MODEL` override convention):
       - Apple Silicon (`macOS arm64` + `mlx-lm`): `mlx-community/Qwen3.5-9B-4bit` (~6.0 GB)
       - Linux / Windows CUDA / CPU (`transformers`): `Qwen/Qwen3.5-9B` loaded in 4-bit NF4
         via `bitsandbytes` on CUDA (~6.0 GB VRAM), or `bfloat16`/`float16` otherwise.
     *(In Alibaba's Qwen3.5 family, `Qwen/Qwen3.5-9B` IS the official instruction-tuned model;
       the raw pretrained checkpoint is named `-Base`.)*

Paths (`graph.nt`, `rag_docs/`) are auto-discovered across submission layouts and UZH mounts.
Secrets are read solely from environment variables or a gitignored `.env` file.
"""

from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

# Prevent hf_xet CAS middleware failures during automatic HuggingFace downloads
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# --- Single deterministic model constants (zero hidden heuristic switching) ---
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_OMLX_MODEL = "Qwen3.5-9B-Claude-4.6-HighIQ-INSTRUCT-HERETIC-UNCENSORED-mlx-4Bit"
DEFAULT_MLX_FALLBACK_MODEL = "mlx-community/Qwen3.5-9B-4bit"
DEFAULT_HF_FALLBACK_MODEL = "Qwen/Qwen3.5-9B"
DEFAULT_SPEAKEASY_HOST = "https://speakeasy.ifi.uzh.ch"


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


def default_fallback_model(prefer_mlx: bool = False) -> str:
    """Return the single deterministic fallback model ID (honors legacy `ATAI_MODEL`)."""
    override = (os.environ.get("ATAI_MODEL") or os.environ.get("HF_LLM_MODEL") or "").strip()
    if override:
        return override
    if prefer_mlx:
        mlx_ov = os.environ.get("ATAI_MLX_MODEL", "").strip()
        return mlx_ov or DEFAULT_MLX_FALLBACK_MODEL
    return DEFAULT_HF_FALLBACK_MODEL


def discover_dataset_dir(root: Path = ROOT_DIR) -> Path:
    """Locate the directory containing `graph.nt` across standard & UZH mount paths."""
    env_val = os.environ.get("DATASET_DIR", "").strip()
    if env_val:
        return Path(env_val)
    candidates = [
        root / "data" / "space_mounts" / "atai-hs26" / "dataset",
        root / "dataset",
        root / "additional_files" / "dataset",
        root,
        root.parent / "dataset",
        root.parent / "data" / "space_mounts" / "atai-hs26" / "dataset",
        root.parent.parent / "data" / "space_mounts" / "atai-hs26" / "dataset",
        Path("/files/data/space_mounts/atai-hs26/dataset"),
        Path("/space-mounts/atai-hs26/dataset"),
        Path("/space_mounts/atai-hs26/dataset"),
    ]
    for d in candidates:
        if (d / "graph.nt").exists():
            return d
    return candidates[0]


def discover_rag_docs_dir(root: Path = ROOT_DIR) -> Path:
    """Locate the directory containing `primary_doc.pdf`, `fallback_doc.pdf`, `script.pdf`."""
    env_val = os.environ.get("RAG_DOCS_DIR", "").strip()
    if env_val:
        return Path(env_val)
    candidates = [
        root / "rag_docs",
        root / "additional_files" / "rag_docs",
        root / "data" / "rag_docs",
        root / "old" / "additional_files" / "rag_docs",
        root.parent / "rag_docs",
    ]
    for d in candidates:
        if (d / "primary_doc.pdf").exists():
            return d
    return candidates[3]


@dataclass(frozen=True)
class Settings:
    root_dir: Path = ROOT_DIR
    rag_docs_dir: Path = discover_rag_docs_dir(ROOT_DIR)
    dataset_dir: Path = discover_dataset_dir(ROOT_DIR)
    cache_dir: Path = Path(os.environ.get("BUILD_CACHE_DIR", str(ROOT_DIR / "build_cache")))
    artifacts_dir: Path = Path(os.environ.get("ARTIFACTS_DIR", str(ROOT_DIR / "artifacts")))
    ledger_path: Path = ROOT_DIR / "LEDGER.jsonl"

    # Compact local bi-encoder embedding model (133 MB, auto-downloads & caches locally)
    embedding_model: str = os.environ.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

    # Deterministic LLM backend ("auto" | "openai" | "mlx" | "transformers" | "ollama" | "offline")
    # auto: oMLX (:8000) -> mlx-lm 4-bit (Apple Silicon) -> transformers 4-bit NF4 (CUDA/Linux) -> offline
    llm_backend: str = os.environ.get("LLM_BACKEND", "auto").lower()

    # Primary fast server: local OpenAI-compatible oMLX / vLLM / llama-server
    llm_base_url: str = os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1")
    llm_api_key: str = os.environ.get("LLM_API_KEY", "sk-local-not-required")
    llm_model: str = os.environ.get("LLM_MODEL", DEFAULT_OMLX_MODEL)

    # Deterministic in-process 4-bit Instruct fallback (honors legacy ATAI_MODEL env var)
    mlx_llm_model: str = os.environ.get("ATAI_MLX_MODEL", DEFAULT_MLX_FALLBACK_MODEL).strip()
    hf_llm_model: str = (os.environ.get("ATAI_MODEL") or os.environ.get("HF_LLM_MODEL") or "").strip()
    hf_load_in_4bit: bool = os.environ.get("HF_LOAD_IN_4BIT", "true").lower() in ("1", "true", "yes")

    # Optional explicit Ollama override (only used when --backend ollama / LLM_BACKEND=ollama)
    ollama_base_url: str = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    ollama_model: str = os.environ.get("OLLAMA_MODEL", "qwen3.5:9b")

    llm_timeout_s: float = float(os.environ.get("LLM_TIMEOUT_S", "75.0"))
    llm_max_workers: int = int(os.environ.get("LLM_MAX_WORKERS", "3"))

    # UZH Speakeasy server configuration (read from env / gitignored .env; never commit secrets)
    speakeasy_host: str = os.environ.get("SPEAKEASY_HOST", DEFAULT_SPEAKEASY_HOST)
    speakeasy_username: str = os.environ.get("SPEAKEASY_USERNAME", "")
    speakeasy_password: str = os.environ.get("SPEAKEASY_PASSWORD", "")

    # Routing & reasoning configuration
    routing_mode: str = os.environ.get("ROUTING_MODE", "semantic").lower()
    rec_decay_turns: int = int(os.environ.get("REC_DECAY_TURNS", "2"))
    reasoning_mode: str = os.environ.get("REASONING_MODE", "auto").lower()

    # RAG context budgets (full R@5=1.000 passages without clipping)
    rag_top_k: int = int(os.environ.get("RAG_TOP_K", "5"))
    rag_max_context_chars: int = int(os.environ.get("RAG_MAX_CONTEXT_CHARS", "6000"))

    enable_tags: bool = os.environ.get("ENABLE_TAGS", "true").lower() in ("1", "true", "yes")
    use_llm_rag_extractor: bool = os.environ.get("USE_LLM_RAG_EXTRACTOR", "true").lower() in (
        "1", "true", "yes",
    )

    @property
    def legal_db_path(self) -> Path:
        return self.cache_dir / "legal_kb.sqlite"

    @property
    def legal_emb_path(self) -> Path:
        return self.cache_dir / "legal_embeddings.npz"

    @property
    def oxigraph_dir(self) -> Path:
        return self.cache_dir / "oxigraph_store"

    @property
    def kg_sqlite_path(self) -> Path:
        return self.cache_dir / "kg_index.sqlite"

    @property
    def cf_npz_path(self) -> Path:
        return self.cache_dir / "cf_matrix.npz"

    @property
    def kg_manifest_path(self) -> Path:
        return self.cache_dir / "kg_manifest.json"


# Backward-compatible helper alias
def recommended_hf_llm_model() -> str:
    return default_fallback_model(prefer_mlx=False)


def get_settings() -> Settings:
    return Settings()
