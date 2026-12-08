"""Centralized, environment-driven configuration with portable path auto-discovery.

Works out-of-the-box on both the developer's Mac (oMLX) and any grader's machine
(Linux GPU, Apple Silicon, Windows, or UZH JupyterHub space mounts) without
hardcoded absolute paths or embedded secrets.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

# Prevent broken hf_xet CAS middleware failures during automatic HF model downloads
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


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
    """Locate the directory containing `primary_doc.pdf` / `fallback_doc.pdf` / `script.pdf`."""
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


def recommended_hf_llm_model() -> str:
    """Choose a portable, non-gated open-weight HuggingFace Qwen model matched to hardware."""
    override = (os.environ.get("HF_LLM_MODEL") or os.environ.get("ATAI_MODEL") or "").strip()
    if override:
        return override
    try:
        import torch

        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if vram_gb >= 12.0:
                return "Qwen/Qwen3.5-4B"
            return "Qwen/Qwen3.5-2B"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            # Apple Silicon unified memory
            pages = os.sysconf("SC_PHYS_PAGES") if hasattr(os, "sysconf") else 0
            psize = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 0
            ram_gb = (pages * psize) / (1024 ** 3)
            if ram_gb >= 16.0:
                return "Qwen/Qwen3.5-4B"
    except Exception:
        pass
    return "Qwen/Qwen3.5-2B"


@dataclass(frozen=True)
class Settings:
    root_dir: Path = ROOT_DIR
    # Raw inputs (auto-discovered across submission layout & UZH space mounts)
    rag_docs_dir: Path = discover_rag_docs_dir(ROOT_DIR)
    dataset_dir: Path = discover_dataset_dir(ROOT_DIR)
    # Pre-built fast indexes
    cache_dir: Path = Path(os.environ.get("BUILD_CACHE_DIR", str(ROOT_DIR / "build_cache")))
    artifacts_dir: Path = Path(os.environ.get("ARTIFACTS_DIR", str(ROOT_DIR / "artifacts")))
    ledger_path: Path = ROOT_DIR / "LEDGER.jsonl"

    # Shared compact bi-encoder embedding model (133 MB, auto-downloads from HF & caches locally)
    embedding_model: str = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    # Portable local LLM backend ("auto" | "openai" | "ollama" | "transformers" | "offline")
    # auto order: OpenAI-compat server (oMLX/vLLM/LM Studio) -> Ollama (:11434) -> auto HF transformers -> offline
    llm_backend: str = os.environ.get("LLM_BACKEND", "auto").lower()

    # OpenAI-compatible local server (oMLX, vLLM, llama-server, LM Studio, mlx_lm.server)
    llm_base_url: str = os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1")
    llm_api_key: str = os.environ.get("LLM_API_KEY", "sk-local-not-required")
    llm_model: str = os.environ.get(
        "LLM_MODEL",
        "Qwen3.5-9B-Claude-4.6-HighIQ-INSTRUCT-HERETIC-UNCENSORED-mlx-4Bit",
    )

    # Ollama local server fallback
    ollama_base_url: str = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    ollama_model: str = os.environ.get("OLLAMA_MODEL", "qwen3:8b")

    # Automatic in-process HuggingFace fallback (compatible with legacy ATAI_MODEL env var)
    hf_llm_model: str = (os.environ.get("HF_LLM_MODEL") or os.environ.get("ATAI_MODEL") or "").strip()

    llm_timeout_s: float = float(os.environ.get("LLM_TIMEOUT_S", "75.0"))
    llm_max_workers: int = int(os.environ.get("LLM_MAX_WORKERS", "3"))

    # Speakeasy server configuration (read from env / gitignored .env; never hardcode passwords)
    speakeasy_host: str = os.environ.get("SPEAKEASY_HOST", "https://speakeasy.ifi.uzh.ch")
    speakeasy_username: str = os.environ.get("SPEAKEASY_USERNAME", "")
    speakeasy_password: str = os.environ.get("SPEAKEASY_PASSWORD", "")

    # Routing strategy ("semantic" = DB-grounded LLM-first router | "fast" = aggressive regex shortcuts)
    routing_mode: str = os.environ.get("ROUTING_MODE", "semantic").lower()
    # Mark recommender state dormant after this many consecutive non-REC turns
    rec_decay_turns: int = int(os.environ.get("REC_DECAY_TURNS", "2"))

    # Adaptive reasoning ("off" | "auto" | "always")
    reasoning_mode: str = os.environ.get("REASONING_MODE", "auto").lower()

    # RAG context tuning (full R@5=1.000 passages without clipping)
    rag_top_k: int = int(os.environ.get("RAG_TOP_K", "5"))
    rag_max_context_chars: int = int(os.environ.get("RAG_MAX_CONTEXT_CHARS", "6000"))

    # Behavior toggles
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


def get_settings() -> Settings:
    return Settings()
