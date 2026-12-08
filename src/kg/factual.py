"""Stage 1 (raw SPARQL pass-through) & Stage 2 (Factual KG QA via SPARQL 1.1).

Execution flow:
  1. Raw SPARQL detector -> executes directly on Rust pyoxigraph (<5 ms!).
  2. Fast deterministic rules parser -> builds genuine SPARQL 1.1 -> executes on pyoxigraph (<5 ms!).
     Handles: single-hop fwd/inv, multi-value ("and"-concatenated), quoted titles,
     typos via rapidfuzz, earliest/latest/highest/lowest superlatives, COUNT ("how many"),
     year filters (after/before/in YYYY), rating filters, negation/exclusion ("except X"),
     and graceful messaging for predicates absent from graph.nt (P2047 duration, P570 death date).
  3. Qwen3.5 structured fallback (via oMLX json_schema, static prefix, synthetic disjoint examples!)
     when rules fail to extract/link entity or predicate -> builds SPARQL -> executes on pyoxigraph!
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Literal, Optional

from pydantic import BaseModel, Field

from ..llm_client import OMLXClient
from .store import (
    KGStore,
    P_BIRTH,
    P_BOX_OFFICE,
    P_DEATH,
    P_DURATION,
    P_RATING,
    P_RELEASE,
    P_TAG,
    RDFS_LABEL,
    WDT,
    norm_text,
)

RAW_SPARQL_RE = re.compile(
    r"^\s*(?:(?:PREFIX|BASE)\s+[^\n]+\s+)*\b(SELECT|ASK|CONSTRUCT|DESCRIBE)\b[\s\S]+\bWHERE\b\s*\{",
    re.I,
)
RAW_ASK_RE = re.compile(r"^\s*(?:PREFIX\s+[^\n]+\s+)*ASK\s*\{", re.I)

RELATION_KEYWORDS: dict[str, list[str]] = {
    "P57": ["director", "directed", "direct", "directing", "made by"],
    "P58": ["screenplay", "screenwriter", "writer", "wrote", "written by", "written"],
    "P495": ["country of origin", "countries of origin", "country", "origin"],
    "P577": ["release date", "publication date", "released", "release", "come out", "came out", "premiere", "premiered", "first watch", "hit cinemas", "in cinemas", "in theaters"],
    "P166": ["award", "awards", "receive", "received", "won", "win", "oscars", "oscar"],
    "P1411": ["nominated for", "nominated", "nomination", "nominations"],
    "P86": ["composer", "composed", "compose", "scored by", "score", "music", "soundtrack"],
    "P161": ["actor", "actress", "cast member", "cast", "starring", "starred", "star", "played in", "acted in", "appeared in", "been in", "performed by", "performed", "performer", "performers"],
    "P136": ["genre", "genres"],
    "P162": ["producer", "produced", "produce"],
    "P1431": ["executive producer"],
    "P344": ["director of photography", "cinematographer", "cinematography"],
    "P1040": ["film editor", "editor", "edited"],
    "P2554": ["production designer", "production design"],
    "P2515": ["costume designer", "costume design", "costumed by", "costumes"],
    "P272": ["production company", "studio", "produced by studio"],
    "P750": ["distributed by", "distribution company", "distributor", "distributed"],
    "P437": ["distribution format"],
    "P4969": ["derivative work", "remake"],
    "P144": ["based on", "adapted from"],
    "P921": ["main subject", "subject"],
    "P345": ["imdb identifier", "imdb id", "imdb"],
    "P2142": ["box office", "gross", "revenue"],
    "P156": ["followed by", "sequel"],
    "P155": ["preceded by", "prequel"],
    "P674": ["characters", "character"],
    "P364": ["original language", "language"],
    "P915": ["filming location", "filmed in", "shot in"],
    "P840": ["narrative location", "takes place", "set in"],
    "P19": ["place of birth", "birthplace", "born in", "where born"],
    "P20": ["place of death", "died in"],
    "P509": ["cause of death"],
    "P569": ["date of birth", "birthday", "born"],
    "P570": ["date of death", "died"],
    "P27": ["country of citizenship", "citizenship", "nationality"],
    "P26": ["spouse", "married to", "wife", "husband"],
    "P25": ["mother"],
    "P22": ["father"],
    "P69": ["educated at", "alma mater", "university", "studied at"],
    "P2047": ["duration", "runtime", "running time", "length"],
    "P106": ["occupation", "profession"],
    "P21": ["gender", "sex"],
    "P1412": ["languages spoken", "speaks", "speak"],
    P_TAG: ["user tag", "tag", "tags"],
    P_RATING: ["user rating", "average rating", "audience rating", "rating"],
}

RELATION_PATTERNS = [
    (re.compile(r"\bwhere\b.*\bborn\b", re.I), WDT + "P19"),
    (re.compile(r"\bwhere\b.*\bdie[ds]?\b", re.I), WDT + "P20"),
    (re.compile(r"\bwhen\b.*\bborn\b", re.I), WDT + "P569"),
    (re.compile(r"\bwhen\b.*\bdie[ds]?\b", re.I), WDT + "P570"),
    (re.compile(r"\bhow\b.*\bdie[ds]?\b", re.I), WDT + "P509"),
    (re.compile(r"\bhow long\b", re.I), WDT + "P2047"),
    (re.compile(r"\bwhen\b.*\b(?:release[ds]?|come out|came out|premiere[ds]?|first\s+watch|in\s+cinemas|in\s+theaters)\b", re.I), WDT + "P577"),
    (re.compile(r"\bwho\b.*\b(?:directe+d|made)\b", re.I), WDT + "P57"),
    (re.compile(r"\bwho\b.*\b(?:wrote|screenplay)\b", re.I), WDT + "P58"),
    (re.compile(r"\b(?:who|whose)\b.*\b(?:composed|composer|scored|music|score|soundtrack)\b", re.I), WDT + "P86"),
    (re.compile(r"\bwho\b.*\b(?:performed|starred|acted)\b|\bperformed\s+by\s+who\b", re.I), WDT + "P161"),
]

QUOTE_RE = re.compile(r"(?<!\w)(['\"“‘])(.+?)(['\"”’])(?!\w)")
NEG_RE = re.compile(
    r"[,\s]*\b(?:excluding|except(?:\s+for)?|but\s+not|and\s+not|other\s+than|apart\s+from|aside\s+from)\b\s+(['\"“‘]?)(.+?)\1\s*[?.!]*$",
    re.I,
)
SORT_WORDS = {
    "most recent": ("DESC", "date"), "earliest": ("ASC", "date"), "oldest": ("ASC", "date"),
    "older than all": ("ASC", "date"), "newer than all": ("DESC", "date"),
    "first": ("ASC", "date"), "latest": ("DESC", "date"), "newest": ("DESC", "date"),
    "youngest": ("DESC", "date"), "last": ("DESC", "date"),
    "shortest": ("ASC", "duration"), "longest": ("DESC", "duration"),
    "highest": ("DESC", "number"), "lowest": ("ASC", "number"),
    "best rated": ("DESC", "number"), "top rated": ("DESC", "number"), "worst rated": ("ASC", "number"),
}
SORT_RE = re.compile(
    r"\b(most recent|older than all|newer than all|earliest|oldest|youngest|latest|newest|shortest|longest|highest|lowest|"
    r"(?:best|top|worst)[\s-]+rated|first|last)\b"
    r"(?:\s+(?:release|released|publication|user|average|audience|imdb))*(?:\s+(?:date|rating|score))?",
    re.I,
)
COUNT_RE = re.compile(r"\bhow many\b", re.I)
YEAR_RE = re.compile(r"\b(after|before|since|in|from|during|until|on)\s+(\d{4}(?:-\d{2}-\d{2})?)\b", re.I)
YEAR_OPS = {"after": ">", "since": ">=", "before": "<", "in": "=", "from": "=", "during": "=", "until": "<=", "on": "="}

QUESTION_WORDS = {"who", "whose", "what", "which", "when", "where", "how", "why", "is", "are", "was", "were", "did", "do", "does", "could", "can", "name", "list", "tell", "give", "show", "please"}
CONNECTORS = {"of", "the", "and", "in", "on", "at", "for", "to", "a", "an", "de", "la", "le", "von", "van", "by", "vs", "vs."}
FILLER_WORDS = QUESTION_WORDS | {"the", "a", "an", "of", "in", "by", "for", "to", "movie", "movies", "film", "films", "has", "have", "had", "that", "with", "me", "made", "make", "makes", "person", "actor", "director", "receive", "received", "its", "their", "people", "plays", "played", "all", "her", "his", "other", "ones", "one", "cinemas", "theaters"}
STOP_MENTIONS = {"who", "what", "which", "when", "where", "how", "movie", "movies", "film", "films", "country", "countries", "award", "awards", "origin", "composer", "screenplay", "director", "actor", "actors", "genre", "date", "release date", "imdb", "imdb id", "imdb identifier"}

# Synthetic examples ONLY — strictly disjoint from course illustrative examples & eval sets!
FACTUAL_LLM_SYSTEM = """Extract the target entity, Wikidata relation phrase, optional excluded entity, optional sort, optional count flag, and optional year filter from a factual movie/person question.
Output ONLY valid JSON matching the schema. NEVER output <analysis> or <think> tags.
Copy the entity verbatim from the question (even if slightly misspelled).

Examples:
Q: Who directed 'Casablanca'?
{"entity": "Casablanca", "relation": "director", "exclude": null, "sort": null, "is_count": false, "year_op": null, "year_val": null}
Q: Which film starring 'Meryl Streep' has the latest release date?
{"entity": "Meryl Streep", "relation": "cast member", "exclude": null, "sort": "DESC", "is_count": false, "year_op": null, "year_val": null}
Q: How many movies did 'Akira Kurosawa' direct after 1960?
{"entity": "Akira Kurosawa", "relation": "director", "exclude": null, "sort": null, "is_count": true, "year_op": ">", "year_val": "1960"}"""


class FactualParseSchema(BaseModel):
    entity: str = Field(description="Exact entity mention from the question.")
    relation: str = Field(description="Short property phrase, e.g. director, screenplay, release date, imdb id.")
    exclude: Optional[str] = Field(default=None, description="Excluded entity if any, else null.")
    sort: Optional[Literal["ASC", "DESC"]] = Field(default=None, description="ASC for earliest/oldest/lowest, DESC for latest/newest/highest.")
    is_count: bool = Field(default=False, description="True if asking 'how many'.")
    year_op: Optional[Literal[">", ">=", "<", "<=", "="]] = Field(default=None)
    year_val: Optional[str] = Field(default=None)


@dataclass
class FactualResult:
    answer: str
    items: list[str]
    sparql: str
    found: bool
    source: str  # "raw_sparql" | "rules" | "llm" | "missing_pred" | "none"
    latency_ms: float
    llm_ms: float = 0.0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


def is_raw_sparql(text: str) -> bool:
    t = (text or "").strip()
    return bool(RAW_SPARQL_RE.match(t) or RAW_ASK_RE.match(t))


def _puri(key: str) -> str:
    return key if key.startswith("http") else WDT + key


def _join_and(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + ", and " + items[-1]


def _clean_mention(text: str) -> str:
    t = (text or "").strip(" '\"“”‘’?.!,;:")
    for pref in (r"^the movie\s+", r"^a movie\s+", r"^movie\s+", r"^the film\s+", r"^a film\s+", r"^film\s+", r"^the actor\s+", r"^the director\s+"):
        t = re.sub(pref, "", t, flags=re.I)
    return t.strip(" '\"“”‘’?.!,;:")


def _strip_eval_prefix(q: str) -> str:
    s = (q or "").strip()
    s = re.sub(r"^please\s+answer\s+this\s+question(?:\s+with\s+a\s+factual\s+approach)?\s*:\s*", "", s, flags=re.I)
    return s.strip()


def _capitalised_runs(q: str) -> list[tuple[str, int]]:
    tokens, runs, cur, pend, start = q.split(), [], [], [], 0

    def flush():
        nonlocal cur, pend
        if cur:
            runs.append((" ".join(cur), start))
        cur, pend = [], []

    for i, tok in enumerate(tokens):
        core = tok.strip("?,;!()'\"“”‘’")
        if core[:1].isupper() or (core[:1].isdigit() and not re.fullmatch(r"\d{4}", core)):
            if not cur:
                start = i
            cur.extend(pend)
            pend = []
            cur.append(core)
        elif core.lower() in CONNECTORS and cur:
            pend.append(core)
        else:
            flush()
        if tok[-1:] in ("?", ",", ";", "!"):
            flush()
    flush()
    return runs


class FactualQAEngine:
    """Fast SPARQL 1.1 factual QA backed by Rust pyoxigraph + Qwen3.5 fallback."""

    _DEFAULT_PREFIXES = (
        ("wd:", "PREFIX wd: <http://www.wikidata.org/entity/>\n"),
        ("wdt:", "PREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"),
        ("rdfs:", "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"),
        ("schema:", "PREFIX schema: <http://schema.org/>\n"),
        ("ddis:", "PREFIX ddis: <http://ddis.ch/atai/>\n"),
    )

    def __init__(self, kg: KGStore, llm: Optional[OMLXClient] = None, max_answers: int = 25):
        self.kg = kg
        self.llm = llm
        self.max_answers = max_answers
        pairs = [(kw, _puri(pid)) for pid, kws in RELATION_KEYWORDS.items() for kw in kws]
        pairs.sort(key=lambda x: -len(x[0]))
        self.kw_rx = [(re.compile(rf"\b{re.escape(kw)}(?:s|es)?\b", re.I), uri) for kw, uri in pairs]
        self.kw_words = {norm_text(kw) for kw, _ in pairs}
        # Pre-normalize predicate labels from graph.nt for fuzzy predicate matching
        self.pred_norm_map: dict[str, str] = {
            norm_text(lbl): uri for uri, lbl in kg.pred_labels.items() if norm_text(lbl)
        }
        self.pred_norm_list = list(self.pred_norm_map.keys())

    def execute_raw_sparql(self, query: str) -> FactualResult:
        t0 = time.perf_counter()
        # Auto-prepend standard Wikidata/ATAI prefixes when shorthand is used without PREFIX header
        q_exec = query.strip()
        head_add = ""
        low_q = q_exec.lower()
        for pref, decl in self._DEFAULT_PREFIXES:
            if pref in q_exec and f"prefix {pref}" not in low_q:
                head_add += decl
        if head_add:
            q_exec = head_add + q_exec
        try:
            res = self.kg.sparql_query(q_exec, max_rows=30)
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            if res["kind"] == "ask":
                val = "Yes" if res["value"] else "No"
                return FactualResult(f"The factual answer is: {val}.", [val], query, True, "raw_sparql", dt)
            rows = res["rows"]
            if not rows:
                return FactualResult("The SPARQL query returned no results.", [], query, False, "raw_sparql", dt)
            formatted_rows = []
            for r in rows:
                cells = []
                for c in r:
                    if c is None:
                        continue
                    dm = re.match(r"^(\d{4}-\d{2}-\d{2})", c)
                    cells.append(dm.group(1) if dm else c)
                if cells:
                    formatted_rows.append(" | ".join(cells))
            uniq = list(dict.fromkeys(formatted_rows))
            ans = f"The factual answer is: {_join_and(uniq[:15])}."
            return FactualResult(ans, uniq[:15], query, True, "raw_sparql", dt)
        except Exception as exc:
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            return FactualResult(f"Invalid or failed SPARQL query: {str(exc)[:140]}", [], query, False, "raw_sparql", dt)

    def _iter_mentions(self, q: str) -> list[tuple[str, bool]]:
        out: list[tuple[str, bool]] = []
        seen: set[str] = set()

        def push(cand: str, quoted: bool, check_kw: bool = True):
            c = _clean_mention(cand)
            k = c.lower()
            if not c or k in STOP_MENTIONS or k in seen:
                return
            if check_kw and norm_text(c) in self.kw_words:
                # Never drop article-prefixed or capitalized known movie titles (e.g. "The Father", "Mother")
                if not (re.match(r"^(?:the|a|an)\s+", c, re.I) or (c[:1].isupper() and norm_text(c) in self.kg.movie_labels)):
                    return
            seen.add(k)
            out.append((c, quoted))

        for m in QUOTE_RE.finditer(q):
            # Ignore apostrophe contractions like don't / '90s
            span = m.group(2).strip()
            if len(span) >= 2 and not re.fullmatch(r"s|t|m|re|ve|ll|d", span.lower()):
                push(span, True, check_kw=False)

        for text, start in _capitalised_runs(q):
            words = text.split()
            if start == 0:
                while words and words[0].lower() in QUESTION_WORDS:
                    words.pop(0)
            if words:
                push(" ".join(words), False)

        # Residual after stripping relation keywords & fillers (handles lowercase typos like "inceptoin")
        rest = q
        for rx, _ in self.kw_rx:
            rest = rx.sub(" ", rest)
        rest = YEAR_RE.sub(" ", COUNT_RE.sub(" ", SORT_RE.sub(" ", rest)))
        toks = [t.strip("?,.'\"“”‘’!") for t in rest.split()]
        while toks and (not toks[0] or toks[0].lower() in FILLER_WORDS):
            toks.pop(0)
        while toks and (not toks[-1] or toks[-1].lower() in FILLER_WORDS):
            toks.pop()
        if toks:
            push(" ".join(toks), False)
        return out[:6]

    def _match_predicates(self, text: str) -> list[str]:
        preds: list[str] = []
        for rx, uri in RELATION_PATTERNS:
            if rx.search(text) and uri not in preds:
                preds.append(uri)
        for rx, uri in self.kw_rx:
            if rx.search(text) and uri not in preds:
                preds.append(uri)
        # Fuzzy match against all 502 graph.nt predicate labels when keyword list didn't catch it
        if not preds:
            from rapidfuzz import fuzz, process

            cleaned = norm_text(re.sub(r"\b(who|what|which|when|where|is|are|was|were|did|the|of|for|in|by|movie|film)\b", " ", text, flags=re.I))
            if cleaned and self.pred_norm_list:
                hits = process.extract(cleaned, self.pred_norm_list, scorer=fuzz.token_set_ratio, limit=4, score_cutoff=76)
                for lbl, _, _ in hits:
                    u = self.pred_norm_map[lbl]
                    if u not in preds:
                        preds.append(u)
        return preds

    def _resolve_triple(
        self,
        groups: list[tuple[float, str, list[str]]],
        preds: list[str],
        prefer_inv: bool = False,
    ) -> Optional[tuple[list[str], str, str, float]]:
        dirs = (("inv", self.kg.has_inverse), ("fwd", self.kg.has_forward)) if prefer_inv else (("fwd", self.kg.has_forward), ("inv", self.kg.has_inverse))
        for score, _, uris in groups:
            # Prefer known film/person entities over obscure homonyms
            movie_uris = [u for u in uris if self.kg.is_movie_entity(u)]
            ordered_uris = movie_uris + [u for u in uris if u not in movie_uris]
            for pred in preds:
                if pred not in self.kg.active_preds:
                    continue
                for direction, checker in dirs:
                    ents = [u for u in ordered_uris if checker(u, pred)]
                    if ents:
                        # Prefer movie-subset if multiple homonyms matched
                        m_ents = [u for u in ents if u in self.kg.movies]
                        chosen = m_ents if (direction == "fwd" and m_ents and pred != P_BIRTH) else ents[:4]
                        return chosen, pred, direction, score
        return None

    def _compose_sparql(
        self,
        ents: list[str],
        pred: str,
        direction: str,
        sort: Optional[tuple[str, list[str]]],
        is_count: bool,
        year: Optional[tuple[str, str]],
        exclude_mention: Optional[str],
    ) -> str:
        values = " ".join(f"<{u}>" for u in ents)
        triple = f"?ent <{pred}> ?val ." if direction == "fwd" else f"?val <{pred}> ?ent ."
        core = f"VALUES ?ent {{ {values} }} {triple}"
        extra = ""
        if year and pred != P_RELEASE:
            op, yval = year
            if self.kg.sparql_query(f"ASK {{ {core} ?val <{P_RELEASE}> ?yd . }}")["value"]:
                extra = f' ?val <{P_RELEASE}> ?yd . FILTER(SUBSTR(STR(?yd), 1, {len(yval)}) {op} "{yval}")'

        ex_filter = ""
        if exclude_mention:
            ehits = self.kg.link_entity(exclude_mention, top_k=1, min_score=80.0)
            if ehits:
                ex_uris = ", ".join(f"<{u}>" for u in ehits[0][2])
                ex_filter = f"FILTER(?val NOT IN ({ex_uris}))"

        if is_count:
            return f"SELECT (COUNT(DISTINCT ?val) AS ?final_answer) WHERE {{ {core}{extra} {ex_filter} }}"

        sort_pat, order_by, limit = "", "", f"LIMIT {self.max_answers}"
        if sort:
            sdir, sprops = sort
            sp = next(
                (p for p in sprops if p in self.kg.active_preds and self.kg.sparql_query(f"ASK {{ {core} ?val <{p}> ?sv . }}")["value"]),
                None,
            )
            if sp:
                sort_pat = f"?val <{sp}> ?sort_val ."
                order_by = f"ORDER BY {sdir}(?sort_val)"
                limit = "LIMIT 1"

        sel = "SELECT" if order_by else "SELECT DISTINCT"
        return (
            f"{sel} ?final_answer WHERE {{ {core}{extra} {sort_pat} {ex_filter} "
            f'OPTIONAL {{ ?val <{RDFS_LABEL}> ?label . FILTER(LANG(?label) = "en" || LANG(?label) = "") }} '
            f"BIND(COALESCE(?label, STR(?val)) AS ?final_answer) }} {order_by} {limit}"
        )

    def _run_sparql_items(self, sparql: str) -> list[str]:
        res = self.kg.sparql_query(sparql, max_rows=self.max_answers)
        items: list[str] = []
        for row in res.get("rows", []):
            if not row or row[0] is None:
                continue
            raw = str(row[0])
            dm = re.match(r"^(\d{4}-\d{2}-\d{2})", raw)
            items.append(dm.group(1) if dm else raw)
        return list(dict.fromkeys(items))

    def _sort_props(self, kind: str, intent: str) -> list[str]:
        if kind == "date":
            return [P_RELEASE, P_BIRTH]
        if kind == "duration":
            return [P_DURATION]
        if re.search(r"\b(box office|gross|revenue)\b", intent, re.I):
            return [P_BOX_OFFICE]
        return [P_RATING]

    def _solve_from_candidates(
        self,
        q: str,
        mentions: list[tuple[str, bool]],
        rel_override: Optional[str] = None,
        exclude: Optional[str] = None,
        sort_hint: Optional[str] = None,
        count_hint: bool = False,
        year_hint: Optional[tuple[str, str]] = None,
    ) -> tuple[list[str], str, Optional[str]]:
        cands = []
        saw_missing_pred: Optional[str] = None
        for mention, quoted in mentions:
            groups = self.kg.link_entity(mention, top_k=5, min_score=74.0)
            if not groups:
                continue
            intent = re.sub(re.escape(mention), " ", QUOTE_RE.sub(" ", q), flags=re.I)
            if exclude:
                intent = re.sub(re.escape(exclude), " ", intent, flags=re.I)
            intent = re.sub(r"\s+", " ", intent).strip()

            sm = SORT_RE.search(intent)
            sort = None
            if sm:
                sdir, skind = SORT_WORDS[re.sub(r"[\s-]+", " ", sm.group(1).lower())]
                sort = (sdir, self._sort_props(skind, intent))
            elif sort_hint in ("ASC", "DESC"):
                sort = (sort_hint, self._sort_props("date", intent))

            is_count = count_hint or bool(COUNT_RE.search(intent))
            ym = YEAR_RE.search(intent)
            year = year_hint or ((YEAR_OPS[ym.group(1).lower()], ym.group(2)) if ym else None)

            rel_text = YEAR_RE.sub(" ", COUNT_RE.sub(" ", SORT_RE.sub(" ", intent)))
            preds = []
            if rel_override:
                preds.extend(self._match_predicates(rel_override))
            for p in self._match_predicates(rel_text):
                if p not in preds:
                    preds.append(p)
            if not preds:
                continue

            # Detect explicitly requested but absent dataset predicates (P2047 duration / P570 death date)
            if preds[0] in (P_DURATION, P_DEATH) and preds[0] not in self.kg.active_preds:
                saw_missing_pred = preds[0]

            prefer_inv = bool(re.search(r"^\s*(?:which|what|how many|list|name)\s+(?:movies?|films?)\b", q, re.I))
            resolved = self._resolve_triple(groups, preds, prefer_inv=prefer_inv)
            if not resolved:
                continue
            cands.append((mention, quoted, resolved, sort, is_count, year))
            if quoted and resolved[3] >= 90.0:
                break

        if not cands:
            return [], "", saw_missing_pred

        top_sc = max(c[2][3] for c in cands)
        pool = [c for c in cands if c[2][3] >= top_sc - 8.0]
        mention, _, (ents, pred, direction, _), sort, is_count, year = max(
            pool, key=lambda c: (1 if c[1] else 0, len(c[0]), c[2][3])
        )
        sparql = self._compose_sparql(ents, pred, direction, sort, is_count, year, exclude)
        items = self._run_sparql_items(sparql)
        return items, sparql, None

    def can_answer_fast(self, question: str, min_score: float = 82.0) -> bool:
        """Cheap deterministic probe for pre-routing unambiguous single-hop movie questions."""
        q = _strip_eval_prefix(question)
        if not q:
            return False
        m_neg = NEG_RE.search(q)
        main_q = q[: m_neg.start()].strip(" ,") if m_neg else q
        for mention, quoted in self._iter_mentions(main_q)[:3]:
            groups = self.kg.link_entity(mention, top_k=2, min_score=min_score)
            if not groups:
                continue
            if not any(self.kg.is_movie_entity(u) for u in groups[0][2]):
                continue
            intent = re.sub(re.escape(mention), " ", QUOTE_RE.sub(" ", main_q), flags=re.I)
            preds = self._match_predicates(intent)
            if preds and (quoted or groups[0][0] >= 92.0):
                if self._resolve_triple(groups, preds) is not None or preds[0] in (P_DURATION, P_DEATH):
                    return True
        return False

    def _try_filter_only_sparql(self, q: str) -> Optional[str]:
        """Handle standalone year/rating film queries (e.g. 'How many movies came out in 2015?')."""
        if not re.match(r"^\s*(?:which|what|how\s+many|list|name)\b", q, re.I):
            return None
        if not re.search(r"\b(?:movies?|films?)\b", q, re.I):
            return None
        work = q
        ym = YEAR_RE.search(work)
        date = None
        if ym:
            date = (YEAR_OPS[ym.group(1).lower()], ym.group(2))
            work = work[: ym.start()] + " " + work[ym.end() :]
        rm = re.search(
            r"\b(?:rated|(?:user|average|audience)?\s*rating\s+(?:of\s+)?)"
            r"(above|over|greater\s+than|higher\s+than|below|under|less\s+than|at\s+least|at\s+most|=)?\s*(\d(?:\.\d+)?)\b",
            work,
            re.I,
        )
        rating = None
        if rm:
            op_map = {
                "above": ">", "over": ">", "greater than": ">", "higher than": ">",
                "below": "<", "under": "<", "less than": "<", "at least": ">=", "at most": "<=", "=": "=",
            }
            op_raw = re.sub(r"\s+", " ", (rm.group(1) or "=").strip().lower())
            rating = (op_map.get(op_raw, "="), rm.group(2))
            work = work[: rm.start()] + " " + work[rm.end() :]
        if not date and not rating:
            return None
        allowed = FILLER_WORDS | {"released", "came", "out", "come", "all", "were", "with", "user", "average", "audience", "rating", "score", "many", "release", "date", "a"}
        leftover = [t for t in re.findall(r"[a-z0-9]+", work.lower()) if t not in allowed]
        if leftover:
            return None
        body = "?film <http://www.wikidata.org/prop/direct/P31> <http://www.wikidata.org/entity/Q11424> . "
        if date:
            body += f'?film <{P_RELEASE}> ?d . FILTER(SUBSTR(STR(?d), 1, {len(date[1])}) {date[0]} "{date[1]}") '
        if rating:
            body += f"?film <{P_RATING}> ?r . FILTER(?r {rating[0]} {rating[1]}) "
        if COUNT_RE.search(q):
            return f"SELECT (COUNT(DISTINCT ?film) AS ?final_answer) WHERE {{ {body} }}"
        return (
            f"SELECT DISTINCT ?final_answer WHERE {{ {body} "
            f'OPTIONAL {{ ?film <{RDFS_LABEL}> ?label . FILTER(LANG(?label) = "en" || LANG(?label) = "") }} '
            f"BIND(COALESCE(?label, STR(?film)) AS ?final_answer) }} LIMIT {self.max_answers}"
        )

    def answer(self, question: str) -> FactualResult:
        t0 = time.perf_counter()
        raw = (question or "").strip()
        if is_raw_sparql(raw):
            return self.execute_raw_sparql(raw)

        q = _strip_eval_prefix(raw)
        fq = self._try_filter_only_sparql(q)
        if fq:
            fitems = self._run_sparql_items(fq)
            if fitems:
                return FactualResult(f"The factual answer is: {_join_and(fitems)}.", fitems, fq, True, "rules_filter", round((time.perf_counter() - t0) * 1000.0, 2))
        exclude = None
        m_neg = NEG_RE.search(q)
        main_q = q
        if m_neg:
            cand_ex = _clean_mention(m_neg.group(2))
            if cand_ex and self.kg.link_entity(cand_ex, top_k=1, min_score=80.0):
                exclude = cand_ex
                main_q = q[: m_neg.start()].strip(" ,")

        # 1. Deterministic fast path (<5 ms!)
        mentions = self._iter_mentions(main_q)
        items, sparql, missing_pred = self._solve_from_candidates(main_q, mentions, exclude=exclude)
        if items:
            ans = f"The factual answer is: {_join_and(items)}."
            return FactualResult(ans, items, sparql, True, "rules", round((time.perf_counter() - t0) * 1000.0, 2))

        if missing_pred in (P_DURATION, P_DEATH):
            label = "runtime/duration (P2047)" if missing_pred == P_DURATION else "date of death (P570)"
            return FactualResult(
                f"The provided knowledge graph does not contain {label} data for answering that question.",
                [], "", False, "missing_pred", round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 2. Qwen3.5 structured fallback when phrasing/typos defeat rules
        llm_ms, pt, ct, calls = 0.0, 0, 0, 0
        if self.llm is not None and self.llm.enabled:
            parsed, meta = self.llm.chat_structured(
                FACTUAL_LLM_SYSTEM,
                f"Q: {q}\nJSON:",
                FactualParseSchema,
                max_tokens=128,
            )
            llm_ms, pt, ct, calls = meta.latency_ms, meta.prompt_tokens, meta.completion_tokens, 1
            if parsed and parsed.entity and parsed.relation:
                y_hint = (parsed.year_op, parsed.year_val) if (parsed.year_op and parsed.year_val) else None
                ex_use = exclude or parsed.exclude
                items2, sparql2, mp2 = self._solve_from_candidates(
                    main_q,
                    [(parsed.entity, True)] + mentions,
                    rel_override=parsed.relation,
                    exclude=ex_use,
                    sort_hint=parsed.sort,
                    count_hint=parsed.is_count,
                    year_hint=y_hint,
                )
                if items2:
                    ans = f"The factual answer is: {_join_and(items2)}."
                    return FactualResult(
                        ans, items2, sparql2, True, "llm",
                        round((time.perf_counter() - t0) * 1000.0, 2),
                        llm_ms=llm_ms, llm_calls=calls, prompt_tokens=pt, completion_tokens=ct,
                    )
                if mp2 in (P_DURATION, P_DEATH):
                    label = "runtime/duration (P2047)" if mp2 == P_DURATION else "date of death (P570)"
                    return FactualResult(
                        f"The provided knowledge graph does not contain {label} data.",
                        [], "", False, "missing_pred",
                        round((time.perf_counter() - t0) * 1000.0, 2),
                        llm_ms=llm_ms, llm_calls=calls, prompt_tokens=pt, completion_tokens=ct,
                    )

        return FactualResult(
            "Sorry, I could not find an answer to that factual question in the knowledge graph.",
            [], sparql, False, "none",
            round((time.perf_counter() - t0) * 1000.0, 2),
            llm_ms=llm_ms, llm_calls=calls, prompt_tokens=pt, completion_tokens=ct,
        )
