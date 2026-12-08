"""Centralized, environment-driven configuration (zero hardcoded secrets)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    root_dir: Path = ROOT_DIR
    # Raw inputs
    rag_docs_dir: Path = Path(
        os.environ.get("RAG_DOCS_DIR", str(ROOT_DIR / "old" / "additional_files" / "rag_docs"))
    )
    dataset_dir: Path = Path(
        os.environ.get("DATASET_DIR", str(ROOT_DIR / "data" / "space_mounts" / "atai-hs26" / "dataset"))
    )
    # Pre-built fast indexes
    cache_dir: Path = Path(os.environ.get("BUILD_CACHE_DIR", str(ROOT_DIR / "build_cache")))
    artifacts_dir: Path = Path(os.environ.get("ARTIFACTS_DIR", str(ROOT_DIR / "artifacts")))
    ledger_path: Path = ROOT_DIR / "LEDGER.jsonl"

    # Shared compact bi-encoder embedding model (133 MB, local-cache-first; NOT a generative LLM)
    embedding_model: str = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    # Local OpenAI-compatible oMLX server
    llm_base_url: str = os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1")
    llm_api_key: str = os.environ.get("LLM_API_KEY", "sk-omlx-placeholder")
    llm_model: str = os.environ.get(
        "LLM_MODEL",
        "Qwen3.5-9B-Claude-4.6-HighIQ-INSTRUCT-HERETIC-UNCENSORED-mlx-4Bit",
    )
    llm_timeout_s: float = float(os.environ.get("LLM_TIMEOUT_S", "75.0"))
    llm_max_workers: int = int(os.environ.get("LLM_MAX_WORKERS", "3"))

    # Routing strategy ("semantic" = DB-grounded LLM-first router [recommended live] | "fast" = aggressive regex shortcuts)
    routing_mode: str = os.environ.get("ROUTING_MODE", "semantic").lower()
    # Mark recommender state dormant after this many consecutive non-REC turns (prevents stale leaks!)
    rec_decay_turns: int = int(os.environ.get("REC_DECAY_TURNS", "2"))

    # Adaptive reasoning ("off" = fast flat JSON | "auto" = brief CoT on hard/ambiguous legal Qs | "always" = CoT on all RAG)
    reasoning_mode: str = os.environ.get("REASONING_MODE", "auto").lower()

    # RAG context tuning (generous budgets: full R@5=1.000 passages without clipping)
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
