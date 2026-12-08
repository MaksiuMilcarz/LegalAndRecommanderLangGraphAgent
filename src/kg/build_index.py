"""CLI to build/verify the pre-built Oxigraph + SQLite + CF Movie KG store."""

from __future__ import annotations

import argparse
import json

from ..config import get_settings
from .store import KGStore


def main() -> None:
    ap = argparse.ArgumentParser(description="Build fast Oxigraph + SQLite + CF KG store.")
    ap.add_argument("--force", action="store_true", help="Force full rebuild.")
    args = ap.parse_args()

    s = get_settings()
    store = KGStore(s.oxigraph_dir, s.kg_sqlite_path, s.cf_npz_path, s.kg_manifest_path)
    stats = store.ensure_ready(s.dataset_dir, force_rebuild=args.force)
    print(json.dumps(stats, indent=2))
    store.close()


if __name__ == "__main__":
    main()
