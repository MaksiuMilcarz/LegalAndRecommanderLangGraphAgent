"""CLI to build/verify the offline Hierarchical Legal KB (SQLite FTS5 + float16 embeddings)."""

from __future__ import annotations

import argparse
import json

from ..config import get_settings
from .store import LegalKBStore


def main() -> None:
    ap = argparse.ArgumentParser(description="Build structured Legal KB for ATAI RAG.")
    ap.add_argument("--force", action="store_true", help="Force full rebuild.")
    ap.add_argument("--no-dense", action="store_true", help="Skip dense embeddings (FTS5 only).")
    args = ap.parse_args()

    settings = get_settings()
    store = LegalKBStore(
        db_path=settings.legal_db_path,
        emb_path=settings.legal_emb_path,
        embedding_model_name=settings.embedding_model,
    )
    stats = store.ensure_ready(
        settings.rag_docs_dir,
        with_dense=not args.no_dense,
        force_rebuild=args.force,
    )
    print(json.dumps(stats, indent=2))
    store.close()


if __name__ == "__main__":
    main()
