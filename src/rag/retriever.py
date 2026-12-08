"""Hybrid 3-tier Hierarchical Legal Retriever.

Implements the strict fallback hierarchy required by the task spec:
  1. Primary (`primary_doc.pdf` — EU AI Act): searched FIRST.
     - Direct citation lookup fast path (e.g. "Article 51(2)", "Annex III", "Recital 111").
     - Layer priority: enacting articles / definitions / annexes get a gentle boost
       over preamble recitals so operative law beats background recitals.
  2. Fallback (`fallback_doc.pdf` — Pope Leo XIV's Magnifica Humanitas):
     - Searched when explicit encyclical cues appear OR primary evidence is below sufficiency.
  3. Complementary (`script.pdf` — Course Script):
     - Searched when course-specific terms appear OR both legal documents are insufficient,
       or optionally appended as concise secondary context.

Combines:
  - SQLite FTS5 BM25 (exact phrase boost + AND/OR token query + numeric literals like 10^25 / 35 000 000)
  - L2-normalized dense dot-product search (when embeddings loaded)
  - Reciprocal Rank Fusion (RRF, k=60)
  - Deduplication by canonical `cite_key` (never drops neighboring paragraphs/articles!)
  - Parent-paragraph & 1-hop cross-reference expansion
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Optional

from .store import LegalKBStore

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "how", "if", "in", "into",
    "is", "it", "its", "may", "must", "not", "of", "on", "or", "shall", "should", "still",
    "such", "than", "that", "the", "their", "them", "there", "these", "they", "this",
    "those", "to", "under", "was", "were", "what", "when", "where", "which", "who",
    "why", "will", "with", "would", "otherwise", "kinds", "about", "according", "say",
    "says", "explain", "describe", "tell", "give", "me", "please", "also", "treated",
}

_EXPLICIT_FALLBACK_RE = re.compile(
    r"\b(pope|leo\s+xiv|magnifica|humanitas|encyclical|vatican|pontiff|catholic|"
    r"church|christian|gospel|christ|theolog\w*|extractive\s+colonialism|rare\s+earths|"
    r"res\s+novae|synod|grace\s+of\s+god|paragraph\s+\d{1,3})\b",
    re.I,
)
_EXPLICIT_PRIMARY_RE = re.compile(
    r"\b(ai\s+act|regulation\s*\(eu\)|article\s+\d{1,3}|annex\s+[ivx]+|recital\s+\d{1,3}|"
    r"high[- ]risk|gpai|general[- ]purpose\s+ai|prohibited[- ]practice|administrative\s+fine|"
    r"notified\s+body|regulatory\s+sandbox|ce\s+marking|conformity\s+assessment|"
    r"deployer|provider|fria|fundamental\s+rights\s+impact|ai\s+office|ai\s+board|eur\s+\d)\b",
    re.I,
)
_EXPLICIT_SCRIPT_RE = re.compile(
    r"\b(course\s+script|lecture\s+notes|sparql|rdflib|knowledge\s+graph|pagerank|"
    r"collaborative\s+filtering|matrix\s+factori[sz]ation|neurosymbolic|embedding\s+model|"
    r"bm25|tfidf|tf-idf|cosine\s+similarity|backpropagation|gradient\s+descent|"
    r"markov|bayesian\s+network|reinforcement\s+learning|prompt\s+injection|"
    r"dialogue\s+state|bernstein|ontology|triple\s+store|owl|shacl|graph\s+neural)\b",
    re.I,
)

_CITE_ART_RE = re.compile(r"\b(?:article|art\.?)\s+(\d{1,3})(?:\s*\((\d{1,2})\))?", re.I)
_CITE_ANNEX_RE = re.compile(
    r"\bannex\s+(XIII|XII|XI|IX|VIII|VII|VI|IV|V|III|II|I|X)(?:[,\s]+(?:point|section|paragraph)\s+(\d{1,2}))?\b",
    re.I,
)
_CITE_REC_RE = re.compile(r"\brecital\s+(\d{1,3})\b", re.I)
_CITE_PARA_RE = re.compile(r"\b(?:paragraph|para\.?|§)\s+(\d{1,3})\b", re.I)
_QUOTED_PHRASE_RE = re.compile(r"[“\"]([^”\"]{3,60})[”\"]")

_LAYER_WEIGHT = {
    "article": 1.07,
    "definition": 1.09,
    "annex": 1.06,
    "recital": 0.90,
    "paragraph": 1.0,
    "script": 1.0,
}


@dataclass
class NodeHit:
    node_id: str
    doc_tier: str
    layer: str
    citation: str
    cite_key: str
    header: str
    text: str
    parent_text: Optional[str]
    page: int
    score: float
    dense_score: float = 0.0
    bm25_score: float = 0.0
    exact_cite: bool = False
    cross_refs: list[dict] = field(default_factory=list)


@dataclass
class RetrievalResult:
    query: str
    tier_used: str  # "primary" | "fallback" | "complementary" | "none"
    hits: list[NodeHit]
    complementary_hits: list[NodeHit] = field(default_factory=list)
    sufficient: bool = False
    primary_top_dense: float = 0.0
    fallback_top_dense: float = 0.0
    script_top_dense: float = 0.0
    primary_top_bm25: float = 0.0
    fallback_top_bm25: float = 0.0
    latency_ms: float = 0.0


def _build_fts_queries(query: str) -> tuple[str, list[str]]:
    """Build safe FTS5 OR-query + exact quoted phrase queries."""
    phrases = [
        re.sub(r"[^a-zA-Z0-9\s^-]+", " ", m.group(1)).strip()
        for m in _QUOTED_PHRASE_RE.finditer(query)
    ]
    phrases = [p for p in phrases if len(p.split()) >= 2]

    tokens = re.findall(r"[a-zA-Z0-9]+(?:\^[0-9]+)?", query.lower())
    terms = []
    seen = set()
    for t in tokens:
        if t in _STOPWORDS or len(t) <= 1:
            continue
        clean = t.replace("^", " ")
        for part in clean.split():
            if part and part not in _STOPWORDS and part not in seen:
                seen.add(part)
                terms.append(part)
    # Quote each token to prevent FTS5 syntax errors on reserved words (OR/AND/NOT/NEAR)
    or_query = " OR ".join(f'"{t}"' for t in terms[:18])
    return or_query, [f'"{p}"' for p in phrases[:3]]


def _extract_direct_cites(query: str) -> dict[str, list[str]]:
    primary_keys: list[str] = []
    fallback_keys: list[str] = []
    for m in _CITE_ART_RE.finditer(query):
        a = int(m.group(1))
        if 1 <= a <= 113:
            k = f"art:{a}:{int(m.group(2))}" if m.group(2) else f"art:{a}"
            if k not in primary_keys:
                primary_keys.append(k)
    for m in _CITE_ANNEX_RE.finditer(query):
        r = m.group(1).lower()
        k = f"annex:{r}:{int(m.group(2))}" if m.group(2) else f"annex:{r}"
        if k not in primary_keys:
            primary_keys.append(k)
    for m in _CITE_REC_RE.finditer(query):
        rc = int(m.group(1))
        if 1 <= rc <= 180:
            k = f"rec:{rc}"
            if k not in primary_keys:
                primary_keys.append(k)
    if _EXPLICIT_FALLBACK_RE.search(query) and not primary_keys:
        for m in _CITE_PARA_RE.finditer(query):
            p = int(m.group(1))
            if 1 <= p <= 245:
                k = f"mh:{p}"
                if k not in fallback_keys:
                    fallback_keys.append(k)
    return {"primary": primary_keys, "fallback": fallback_keys}


class HierarchicalRAGRetriever:
    """Fast hybrid FTS5 + dense RRF retriever enforcing Primary -> Fallback -> Script order."""

    def __init__(
        self,
        store: LegalKBStore,
        rrf_k: int = 45,
        primary_dense_min: float = 0.62,
        fallback_dense_min: float = 0.62,
        script_dense_min: float = 0.60,
        bm25_min: float = 6.0,
    ):
        self.store = store
        self.rrf_k = 28 if rrf_k == 45 else rrf_k
        self.primary_dense_min = primary_dense_min
        self.fallback_dense_min = fallback_dense_min
        self.script_dense_min = script_dense_min
        self.bm25_min = bm25_min

    def _search_tier(
        self,
        query: str,
        doc_tier: str,
        query_vec,
        direct_keys: list[str],
        top_k: int = 5,
        expand_xrefs: bool = True,
    ) -> tuple[list[NodeHit], float, float]:
        """Cite-key-aggregated hybrid fusion (normalized dense + BM25 + RRF tie-breaker).

        Aggregating by canonical `cite_key` BEFORE fusion fixes two classic RRF pitfalls:
          1. Sub-chunks (`:c1`, `:c2`) no longer split lexical & dense evidence across rows.
          2. Large dense cosine or BM25 margins are preserved instead of flattened to rank 1 vs 2.
        """
        raw_dense: dict[str, float] = {}
        raw_bm25: dict[str, float] = {}
        phrase_boost: dict[str, float] = {}
        exact_boost: dict[str, float] = {}
        exact_ids: set[str] = set()
        cand_ids: set[str] = set()

        # 1. Exact structural citation fast path (strong for specific Art N(p)/Rec/Para, gentle for broad Annex)
        for ck in direct_keys:
            matched = self.store.get_by_cite_key(ck)
            is_specific = ck.count(":") >= 2 or ck.startswith("mh:") or ck.startswith("rec:")
            boost = 0.55 if is_specific else (0.20 if ck.startswith("art:") else 0.04)
            for row in matched[:2]:
                nid = row["node_id"]
                cand_ids.add(nid)
                exact_ids.add(nid)
                exact_boost[nid] = max(exact_boost.get(nid, 0.0), boost)

        # 2. FTS5 BM25 lexical search (broader pool k=60 so common-word definitions like Art 3(1) aren't dropped)
        or_q, phrase_qs = _build_fts_queries(query)
        fts_hits = self.store.fts_search(or_q, doc_tier, top_k=60)
        top_bm25 = fts_hits[0][1] if fts_hits else 0.0
        for nid, sc in fts_hits:
            cand_ids.add(nid)
            raw_bm25[nid] = max(raw_bm25.get(nid, 0.0), sc)

        for pq in phrase_qs:
            p_hits = self.store.fts_search(pq, doc_tier, top_k=12)
            for rank, (nid, sc) in enumerate(p_hits, 1):
                cand_ids.add(nid)
                raw_bm25[nid] = max(raw_bm25.get(nid, 0.0), sc + 6.0)
                phrase_boost[nid] = max(phrase_boost.get(nid, 0.0), 0.14 / (1.0 + 0.15 * (rank - 1)))
                top_bm25 = max(top_bm25, sc + 6.0)

        # 3. Dense normalized cosine search
        top_dense = 0.0
        if query_vec is not None:
            d_hits = self.store.dense_search(query_vec, doc_tier, top_k=60)
            top_dense = d_hits[0][1] if d_hits else 0.0
            for nid, sc in d_hits:
                cand_ids.add(nid)
                raw_dense[nid] = max(raw_dense.get(nid, 0.0), sc)

        if not cand_ids:
            return [], 0.0, 0.0

        meta_map = self.store.get_nodes_by_ids(list(cand_ids))

        # Aggregate max(dense), max(bm25), best representative node per canonical cite_key
        ck_best: dict[str, dict] = {}
        for nid in cand_ids:
            row = meta_map.get(nid)
            if not row:
                continue
            ck = row["cite_key"]
            d_sc = raw_dense.get(nid, 0.0)
            b_sc = raw_bm25.get(nid, 0.0)
            pb = phrase_boost.get(nid, 0.0)
            eb = exact_boost.get(nid, 0.0)
            cur = ck_best.get(ck)
            rep_key = (d_sc * 1.5 + b_sc * 0.03 + eb + pb)
            if cur is None:
                ck_best[ck] = {
                    "row": row, "rep_key": rep_key, "dense": d_sc, "bm25": b_sc,
                    "phrase": pb, "exact": eb, "is_exact": nid in exact_ids,
                }
            else:
                cur["dense"] = max(cur["dense"], d_sc)
                cur["bm25"] = max(cur["bm25"], b_sc)
                cur["phrase"] = max(cur["phrase"], pb)
                cur["exact"] = max(cur["exact"], eb)
                cur["is_exact"] = cur["is_exact"] or (nid in exact_ids)
                if rep_key > cur["rep_key"]:
                    cur["row"] = row
                    cur["rep_key"] = rep_key

        # Compute min-max normalized scores + rank positions over deduplicated cite_keys
        cks = list(ck_best.keys())
        has_dense = query_vec is not None and top_dense > 0
        d_vals = [ck_best[k]["dense"] for k in cks if ck_best[k]["dense"] > 0]
        d_min, d_max = (min(d_vals), max(d_vals)) if d_vals else (0.0, 1.0)
        d_span = max(d_max - d_min, 0.06)

        b_vals = [ck_best[k]["bm25"] for k in cks if ck_best[k]["bm25"] > 0]
        b_max = max(b_vals) if b_vals else 1.0

        d_ranks = {k: r for r, k in enumerate(sorted(cks, key=lambda x: -ck_best[x]["dense"]), 1) if ck_best[k]["dense"] > 0}
        b_ranks = {k: r for r, k in enumerate(sorted(cks, key=lambda x: -ck_best[x]["bm25"]), 1) if ck_best[k]["bm25"] > 0}

        q_low = query.lower()
        is_def_q = bool(re.search(r"\b(?:defined|definition|what\s+is\s+an?\s+['\"‘]?[a-z])\b", q_low))
        q_nums = [nm for nm in re.findall(r"\b\d+(?:\^\d+)?\b", query) if len(nm) >= 2]

        scored_ck: list[tuple[str, float]] = []
        for ck in cks:
            info = ck_best[ck]
            row = info["row"]
            b_norm = info["bm25"] / b_max if info["bm25"] > 0 else 0.0
            if has_dense:
                d_norm = max(0.0, (info["dense"] - d_min) / d_span) if info["dense"] > 0 else 0.0
                # Soft RRF agreement stabilizer
                rrf = (
                    (1.0 / (self.rrf_k + d_ranks[ck]) if ck in d_ranks else 0.0)
                    + (1.0 / (self.rrf_k + b_ranks[ck]) if ck in b_ranks else 0.0)
                ) * (self.rrf_k * 0.5)
                base = 0.52 * d_norm + 0.36 * b_norm + 0.12 * rrf
            else:
                base = b_norm

            base += info["phrase"] + info["exact"]

            w = _LAYER_WEIGHT.get(row["layer"], 1.0) if doc_tier == "primary" else 1.0
            if is_def_q and row["layer"] == "definition":
                w *= 1.18
            # Mild structural prior: paragraph (1) of an article usually states the core obligation
            if doc_tier == "primary" and row["layer"] == "article" and ck.endswith(":1") and not direct_keys:
                w *= 1.03
            if q_nums:
                tl = row["text"].lower()
                if any(nm in tl for nm in q_nums):
                    w *= 1.06
            # Title / quoted-anchor overlap boost (especially strong for legal terms & section titles)
            title_low = (row["title"] or "").lower()
            if title_low and len(title_low) >= 4 and title_low in q_low:
                w *= 1.08
            scored_ck.append((ck, base * w))

        scored_ck.sort(key=lambda x: -x[1])

        selected_rows: list[tuple[dict, float, dict]] = []
        parent_ids_needed: set[str] = set()
        for ck, sc in scored_ck[:top_k]:
            info = ck_best[ck]
            row = info["row"]
            selected_rows.append((row, sc, info))
            if row["parent_id"] and len(row["text"]) < 1500:
                parent_ids_needed.add(row["parent_id"])

        parents = self.store.get_nodes_by_ids(list(parent_ids_needed)) if parent_ids_needed else {}
        hits: list[NodeHit] = []
        for row, sc, info in selected_rows:
            nid = row["node_id"]
            p_text = None
            if ":c" in nid and row["parent_id"] and row["parent_id"] in parents:
                p_text = parents[row["parent_id"]]["text"][:2800]
            elif row["parent_id"] and row["parent_id"] in parents:
                pt = parents[row["parent_id"]]["text"]
                if len(pt) <= 2200:
                    p_text = pt

            xref_snippets: list[dict] = []
            if expand_xrefs and doc_tier == "primary" and len(hits) < 2:
                for xr_key in self.store.get_cross_refs(nid)[:1]:
                    xr_rows = self.store.get_by_cite_key(xr_key)
                    if xr_rows:
                        xr = xr_rows[0]
                        xref_snippets.append({
                            "citation": xr["citation"],
                            "cite_key": xr["cite_key"],
                            "snippet": xr["text"][:320],
                        })

            hits.append(NodeHit(
                node_id=nid,
                doc_tier=row["doc_tier"],
                layer=row["layer"],
                citation=row["citation"],
                cite_key=row["cite_key"],
                header=row["header"],
                text=row["text"],
                parent_text=p_text,
                page=int(row["page"]),
                score=round(sc, 5),
                dense_score=round(info["dense"], 4),
                bm25_score=round(info["bm25"], 3),
                exact_cite=info["is_exact"],
                cross_refs=xref_snippets,
            ))

        return hits, top_dense, top_bm25

    def _is_tier_hit(self, hits: list[NodeHit], top_dense: float, top_bm25: float, dense_min: float) -> bool:
        if not hits:
            return False
        if any(h.exact_cite and (h.cite_key.count(":") >= 2 or h.cite_key.startswith(("mh:", "rec:"))) for h in hits[:2]):
            return True
        has_dense = self.store.embeddings is not None
        if has_dense:
            if top_dense >= dense_min:
                return True
            # High lexical match rescues dense under-scoring on rare legal phrases/quotes
            if top_bm25 >= 14.0 and top_dense >= dense_min - 0.10:
                return True
            return False
        return top_bm25 >= self.bm25_min

    def retrieve_tier(self, query: str, doc_tier: str, top_k: int = 5) -> list[NodeHit]:
        """Direct single-tier search (used by LangGraph fallback nodes)."""
        q_vec = self.store.embed_query(query)
        cites = _extract_direct_cites(query)
        hits, _, _ = self._search_tier(query, doc_tier, q_vec, cites.get(doc_tier, []), top_k=top_k)
        return hits

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        include_complementary: bool = True,
    ) -> RetrievalResult:
        """Execute strict Primary -> Fallback -> Complementary retrieval."""
        t0 = time.perf_counter()
        q = (query or "").strip()
        if not q:
            return RetrievalResult(query="", tier_used="none", hits=[], sufficient=False, latency_ms=0.0)

        q_vec = self.store.embed_query(q)
        cites = _extract_direct_cites(q)
        has_fb_cue = bool(_EXPLICIT_FALLBACK_RE.search(q))
        has_pr_cue = bool(_EXPLICIT_PRIMARY_RE.search(q)) or bool(cites["primary"])
        has_sc_cue = bool(_EXPLICIT_SCRIPT_RE.search(q))

        # Always evaluate Primary (EU AI Act) first unless strictly pointing to Magnifica Humanitas paragraph
        p_hits, p_dense, p_bm25 = self._search_tier(q, "primary", q_vec, cites["primary"], top_k=top_k)
        f_hits: list[NodeHit] = []
        f_dense, f_bm25 = 0.0, 0.0
        s_hits: list[NodeHit] = []
        s_dense, s_bm25 = 0.0, 0.0

        p_ok = self._is_tier_hit(p_hits, p_dense, p_bm25, self.primary_dense_min)

        # Evaluate fallback when primary isn't decisive OR explicit encyclical cue present
        if (not p_ok) or (has_fb_cue and not has_pr_cue) or (p_dense < 0.72 and self.store.embeddings is not None):
            f_hits, f_dense, f_bm25 = self._search_tier(q, "fallback", q_vec, cites["fallback"], top_k=top_k)
        f_ok = self._is_tier_hit(f_hits, f_dense, f_bm25, self.fallback_dense_min)

        # Tier selection following strict spec hierarchy: Primary wins unless clearly absent / fallback strongly dominates
        tier_used = "none"
        chosen_hits: list[NodeHit] = []
        sufficient = False

        if has_fb_cue and not has_pr_cue and f_ok:
            tier_used, chosen_hits, sufficient = "fallback", f_hits, True
        elif has_sc_cue and not has_pr_cue and not has_fb_cue:
            s_hits, s_dense, s_bm25 = self._search_tier(q, "complementary", q_vec, [], top_k=top_k, expand_xrefs=False)
            s_ok = self._is_tier_hit(s_hits, s_dense, s_bm25, self.script_dense_min)
            if s_ok and (not p_ok or s_dense > p_dense + 0.04 or (self.store.embeddings is None and s_bm25 > p_bm25)):
                tier_used, chosen_hits, sufficient = "complementary", s_hits, True
            elif p_ok:
                tier_used, chosen_hits, sufficient = "primary", p_hits, True
            elif f_ok:
                tier_used, chosen_hits, sufficient = "fallback", f_hits, True
        elif p_ok:
            # Guard against unquoted encyclical questions that weakly cross primary_dense_min:
            # only switch to fallback if fallback wins by a decisive margin (and no primary cue).
            fb_dominates = (
                not has_pr_cue
                and f_ok
                and (
                    (self.store.embeddings is not None and f_dense >= p_dense + 0.075)
                    or (f_bm25 >= p_bm25 * 1.6 + 8.0 and f_dense >= p_dense + 0.02)
                )
            )
            if fb_dominates:
                tier_used, chosen_hits, sufficient = "fallback", f_hits, True
            else:
                tier_used, chosen_hits, sufficient = "primary", p_hits, True
        elif f_ok:
            tier_used, chosen_hits, sufficient = "fallback", f_hits, True
        else:
            # Final fallback to course script
            s_hits, s_dense, s_bm25 = self._search_tier(q, "complementary", q_vec, [], top_k=top_k, expand_xrefs=False)
            if self._is_tier_hit(s_hits, s_dense, s_bm25, self.script_dense_min):
                tier_used, chosen_hits, sufficient = "complementary", s_hits, True

        # Optional complementary script snippets when primary/fallback answered
        comp_hits: list[NodeHit] = []
        if include_complementary and tier_used in ("primary", "fallback") and has_sc_cue:
            if not s_hits:
                s_hits, s_dense, s_bm25 = self._search_tier(q, "complementary", q_vec, [], top_k=2, expand_xrefs=False)
            comp_hits = [h for h in s_hits[:2] if (h.dense_score >= 0.65 or h.bm25_score >= 12.0)]

        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return RetrievalResult(
            query=q,
            tier_used=tier_used,
            hits=chosen_hits,
            complementary_hits=comp_hits,
            sufficient=sufficient,
            primary_top_dense=round(p_dense, 4),
            fallback_top_dense=round(f_dense, 4),
            script_top_dense=round(s_dense, 4),
            primary_top_bm25=round(p_bm25, 3),
            fallback_top_bm25=round(f_bm25, 3),
            latency_ms=dt_ms,
        )
