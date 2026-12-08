"""Persistent SQLite (FTS5 BM25 + AST + Cross-Refs) + float16 Dense Vector Store.

Content-addressed via SHA-256 of PDF files (immune to mtime changes when copying/unzipping).
Supports fast tier-filtered BM25 + exact dot-product cosine search (vectors stored
pre-normalized in float16 -> ~1.5-2.5 MB total for the entire 3-document corpus!).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from .parser import LegalNode, parse_all_documents


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS nodes (
    node_id TEXT PRIMARY KEY,
    doc_tier TEXT NOT NULL,
    source_file TEXT NOT NULL,
    layer TEXT NOT NULL,
    citation TEXT NOT NULL,
    cite_key TEXT NOT NULL,
    header TEXT NOT NULL,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    parent_id TEXT,
    is_leaf INTEGER NOT NULL,
    page INTEGER NOT NULL,
    order_idx INTEGER NOT NULL,
    emb_row INTEGER
);

CREATE INDEX IF NOT EXISTS idx_nodes_tier_leaf ON nodes(doc_tier, is_leaf);
CREATE INDEX IF NOT EXISTS idx_nodes_cite_key ON nodes(cite_key);
CREATE INDEX IF NOT EXISTS idx_nodes_parent ON nodes(parent_id);

CREATE TABLE IF NOT EXISTS cross_refs (
    from_id TEXT NOT NULL,
    to_cite_key TEXT NOT NULL,
    PRIMARY KEY (from_id, to_cite_key)
);

CREATE INDEX IF NOT EXISTS idx_xref_from ON cross_refs(from_id);

CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(
    node_id UNINDEXED,
    doc_tier UNINDEXED,
    layer UNINDEXED,
    header,
    text,
    tokenize='porter unicode61'
);
"""


class LegalKBStore:
    """Thread-safe reader / offline builder for `legal_kb.sqlite` + `legal_embeddings.npz`."""

    def __init__(
        self,
        db_path: Path,
        emb_path: Path,
        embedding_model_name: str = "BAAI/bge-small-en-v1.5",
        embedder=None,
    ):
        self.db_path = Path(db_path)
        self.emb_path = Path(emb_path)
        self.embedding_model_name = embedding_model_name
        self._embedder = embedder

        self._local = threading.local()
        self._conns: list[sqlite3.Connection] = []
        self._conn_lock = threading.Lock()
        self.embeddings: Optional[np.ndarray] = None  # float32 in RAM for fast BLAS dot product
        self.emb_node_ids: list[str] = []
        self.tier_row_indices: dict[str, np.ndarray] = {}
        self.node_row_map: dict[str, int] = {}

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            # Load strictly from local cache first (eliminates HF Hub warning & network latency!)
            try:
                self._embedder = SentenceTransformer(self.embedding_model_name, local_files_only=True)
            except Exception:
                self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(str(self.db_path), check_same_thread=False)
            c.row_factory = sqlite3.Row
            self._local.conn = c
            with self._conn_lock:
                self._conns.append(c)
        return c

    def close(self) -> None:
        with self._conn_lock:
            for c in self._conns:
                try:
                    c.close()
                except Exception:
                    pass
            self._conns.clear()
        self._local = threading.local()

    def compute_manifest(self, docs_dir: Path, with_dense: bool = True) -> dict:
        files = {}
        for fname in ("primary_doc.pdf", "fallback_doc.pdf", "script.pdf"):
            p = docs_dir / fname
            if p.exists():
                files[fname] = sha256_file(p)
        return {
            "schema_version": "2.0",
            "embedding_model": self.embedding_model_name if with_dense else "none",
            "files": files,
        }

    def is_valid(self, docs_dir: Path, require_dense: bool = True) -> bool:
        if not self.db_path.exists():
            return False
        if require_dense and not self.emb_path.exists():
            return False
        try:
            c = sqlite3.connect(str(self.db_path))
            row = c.execute("SELECT value FROM meta WHERE key='manifest'").fetchone()
            c.close()
            if not row:
                return False
            stored = json.loads(row[0])
            expected = self.compute_manifest(docs_dir, with_dense=require_dense)
            return stored == expected
        except Exception:
            return False

    def build(self, docs_dir: Path, with_dense: bool = True, batch_size: int = 64) -> dict:
        """Parse all 3 PDFs into Hierarchical Legal AST, populate SQLite+FTS5 & embeddings."""
        t0 = time.perf_counter()
        self.close()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.db_path.exists():
            self.db_path.unlink()

        nodes, parse_stats = parse_all_documents(docs_dir)
        t_parse = time.perf_counter() - t0

        leaf_nodes = [n for n in nodes if n.is_leaf]
        leaf_id_to_row = {n.node_id: i for i, n in enumerate(leaf_nodes)}

        conn = sqlite3.connect(str(self.db_path))
        conn.executescript(SCHEMA_SQL)

        node_rows = []
        fts_rows = []
        xref_rows = []
        for n in nodes:
            erow = leaf_id_to_row.get(n.node_id) if with_dense else None
            node_rows.append((
                n.node_id, n.doc_tier, n.source_file, n.layer, n.citation, n.cite_key,
                n.header, n.title, n.text, n.parent_id, int(n.is_leaf), n.page, n.order_idx, erow,
            ))
            if n.is_leaf:
                fts_rows.append((n.node_id, n.doc_tier, n.layer, n.header, n.text))
            for xr in n.cross_refs:
                xref_rows.append((n.node_id, xr))

        conn.executemany(
            "INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            node_rows,
        )
        conn.executemany(
            "INSERT INTO nodes_fts(node_id, doc_tier, layer, header, text) VALUES (?,?,?,?,?)",
            fts_rows,
        )
        conn.executemany(
            "INSERT OR IGNORE INTO cross_refs(from_id, to_cite_key) VALUES (?,?)",
            xref_rows,
        )
        conn.execute("INSERT INTO nodes_fts(nodes_fts) VALUES('optimize')")

        t_emb = 0.0
        emb_dim = 0
        if with_dense:
            te0 = time.perf_counter()
            embedder = self._get_embedder()
            texts = [n.contextual_text() for n in leaf_nodes]
            vecs = embedder.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            vecs_f16 = vecs.astype(np.float16)
            emb_dim = int(vecs_f16.shape[1])
            tiers_arr = np.array([n.doc_tier for n in leaf_nodes], dtype=object)
            ids_arr = np.array([n.node_id for n in leaf_nodes], dtype=object)
            np.savez_compressed(
                self.emb_path,
                embeddings=vecs_f16,
                node_ids=ids_arr,
                doc_tiers=tiers_arr,
            )
            t_emb = time.perf_counter() - te0

        manifest = self.compute_manifest(docs_dir, with_dense=with_dense)
        build_stats = {
            **parse_stats,
            "cross_ref_edges": len(xref_rows),
            "embedding_dim": emb_dim,
            "parse_sec": round(t_parse, 2),
            "embed_sec": round(t_emb, 2),
            "total_build_sec": round(time.perf_counter() - t0, 2),
        }
        conn.execute("INSERT INTO meta VALUES ('manifest', ?)", (json.dumps(manifest),))
        conn.execute("INSERT INTO meta VALUES ('stats', ?)", (json.dumps(build_stats),))
        conn.commit()
        conn.close()

        self.load(load_dense=with_dense)
        return build_stats

    def load(self, load_dense: bool = True) -> None:
        if not self.db_path.exists():
            raise FileNotFoundError(f"Legal KB not found at {self.db_path}. Run build first.")
        _ = self.conn()
        if load_dense and self.emb_path.exists():
            data = np.load(self.emb_path, allow_pickle=True)
            # Load as float32 for fast vectorized BLAS matmul (~3-5 MB in RAM)
            self.embeddings = data["embeddings"].astype(np.float32)
            # Re-normalize once after float16 dequantization to guarantee unit length
            norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
            self.embeddings /= np.maximum(norms, 1e-12)
            self.emb_node_ids = [str(x) for x in data["node_ids"].tolist()]
            tiers = [str(x) for x in data["doc_tiers"].tolist()]
            self.node_row_map = {nid: i for i, nid in enumerate(self.emb_node_ids)}
            self.tier_row_indices = {}
            for tier in ("primary", "fallback", "complementary"):
                idx = np.array([i for i, t in enumerate(tiers) if t == tier], dtype=np.int32)
                self.tier_row_indices[tier] = idx

    def ensure_ready(self, docs_dir: Path, with_dense: bool = True, force_rebuild: bool = False) -> dict:
        if not force_rebuild and self.is_valid(docs_dir, require_dense=with_dense):
            self.load(load_dense=with_dense)
            row = self.conn().execute("SELECT value FROM meta WHERE key='stats'").fetchone()
            return json.loads(row[0]) if row else {}
        return self.build(docs_dir, with_dense=with_dense)

    def embed_query(self, query: str) -> Optional[np.ndarray]:
        if self.embeddings is None:
            return None
        embedder = self._get_embedder()
        # BGE models benefit from query instruction prefix for short queries -> passages
        q_text = (
            f"Represent this sentence for searching relevant passages: {query}"
            if "bge-" in self.embedding_model_name.lower()
            else query
        )
        vec = embedder.encode(q_text, normalize_embeddings=True, convert_to_numpy=True)
        return vec.astype(np.float32)

    def dense_search(self, query_vec: np.ndarray, doc_tier: str, top_k: int = 20) -> list[tuple[str, float]]:
        if self.embeddings is None:
            return []
        rows = self.tier_row_indices.get(doc_tier)
        if rows is None or len(rows) == 0:
            return []
        sub = self.embeddings[rows]
        scores = sub @ query_vec  # Pure dot product on unit vectors (no per-query norm!)
        k = min(top_k, len(scores))
        if k == 0:
            return []
        part = np.argpartition(-scores, k - 1)[:k]
        part = part[np.argsort(-scores[part])]
        return [(self.emb_node_ids[int(rows[i])], float(scores[i])) for i in part]

    def fts_search(self, fts_query: str, doc_tier: str, top_k: int = 20) -> list[tuple[str, float]]:
        if not fts_query.strip():
            return []
        try:
            rows = self.conn().execute(
                """
                SELECT node_id, -bm25(nodes_fts, 2.0, 1.0) AS score
                FROM nodes_fts
                WHERE nodes_fts MATCH ? AND doc_tier = ?
                ORDER BY bm25(nodes_fts, 2.0, 1.0)
                LIMIT ?
                """,
                (fts_query, doc_tier, top_k),
            ).fetchall()
            return [(r["node_id"], float(r["score"])) for r in rows]
        except sqlite3.OperationalError:
            return []

    def get_nodes_by_ids(self, node_ids: list[str]) -> dict[str, dict]:
        if not node_ids:
            return {}
        placeholders = ",".join("?" for _ in node_ids)
        rows = self.conn().execute(
            f"SELECT * FROM nodes WHERE node_id IN ({placeholders})",
            node_ids,
        ).fetchall()
        return {r["node_id"]: dict(r) for r in rows}

    def get_by_cite_key(self, cite_key: str) -> list[dict]:
        rows = self.conn().execute(
            "SELECT * FROM nodes WHERE cite_key = ? ORDER BY is_leaf ASC, order_idx ASC",
            (cite_key,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_article_children(self, parent_id: str, limit: int = 8) -> list[dict]:
        rows = self.conn().execute(
            "SELECT * FROM nodes WHERE parent_id = ? ORDER BY order_idx ASC LIMIT ?",
            (parent_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_cross_refs(self, node_id: str) -> list[str]:
        rows = self.conn().execute(
            "SELECT to_cite_key FROM cross_refs WHERE from_id = ?",
            (node_id,),
        ).fetchall()
        return [r["to_cite_key"] for r in rows]
