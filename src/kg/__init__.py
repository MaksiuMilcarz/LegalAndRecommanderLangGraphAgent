"""Knowledge Graph store (pyoxigraph Rust SPARQL 1.1 + SQLite FTS5 + dense CF), Factual QA, and Recommender."""

from .store import KGStore, norm_text

__all__ = ["KGStore", "norm_text"]
