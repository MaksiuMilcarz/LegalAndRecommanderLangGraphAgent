"""Fast memory-mapped Knowledge Graph store (pyoxigraph + SQLite + dense CF).

Replaces ~70s pure-Python rdflib.Graph parsing with:
  - `pyoxigraph.Store` (Rust RocksDB, full SPARQL 1.1, warm load < 0.05 s!)
  - Compact `kg_index.sqlite` (entity labels, predicate labels, movie metadata,
    person cross-role map, FTS5 theme/plot/comment search, calibrated rating stats)
  - Dense `cf_matrix.npz` (12,421 items x 100 users, float16, ~2.5 MB, <0.2 ms CF!)
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import pickle
import re
import shutil
import sqlite3
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pyoxigraph as ox
from rapidfuzz import fuzz, process

WDT = "http://www.wikidata.org/prop/direct/"
WD = "http://www.wikidata.org/entity/"
ATAI = "http://ddis.ch/atai/"
RDFS_LABEL = "http://www.w3.org/2000/01/rdf-schema#label"
SCHEMA_DESC = "http://schema.org/description"

P_INSTANCE_OF = WDT + "P31"
P_GENRE = WDT + "P136"
P_DIRECTOR = WDT + "P57"
P_WRITER = WDT + "P58"
P_ACTOR = WDT + "P161"
P_COMPOSER = WDT + "P86"
P_COSTUME = WDT + "P2515"
P_PRODUCER = WDT + "P162"
P_CINEMATOGRAPHER = WDT + "P344"
P_EDITOR = WDT + "P1040"
P_PROD_DESIGNER = WDT + "P2554"
P_STUDIO = WDT + "P272"
P_COUNTRY = WDT + "P495"
P_AWARD = WDT + "P166"
P_NOMINATED = WDT + "P1411"
P_LANGUAGE = WDT + "P364"
P_SUBJECT = WDT + "P921"
P_RELEASE = WDT + "P577"
P_DURATION = WDT + "P2047"
P_BOX_OFFICE = WDT + "P2142"
P_BIRTH = WDT + "P569"
P_DEATH = WDT + "P570"
P_IMDB = WDT + "P345"
P_TITLE = WDT + "P1476"
P_RATING = ATAI + "rating"
P_TAG = ATAI + "tag"

PERSON_PREDS = (
    P_DIRECTOR,
    P_ACTOR,
    P_WRITER,
    P_COMPOSER,
    P_COSTUME,
    P_CINEMATOGRAPHER,
    P_PRODUCER,
    P_EDITOR,
    P_PROD_DESIGNER,
)

MOVIE_ATTR_PREDS = set(PERSON_PREDS) | {
    P_GENRE, P_STUDIO, P_COUNTRY, P_AWARD, P_NOMINATED, P_LANGUAGE, P_SUBJECT,
}

FEATURE_FILM_CLASSES = {
    WD + "Q11424",     # film
    WD + "Q202866",    # animated film
    WD + "Q506240",    # television film
    WD + "Q29168811",  # animated feature film
    WD + "Q226730",    # silent film
    WD + "Q93204",     # documentary film
    WD + "Q24869",     # feature film
    WD + "Q229390",    # 3D film
    WD + "Q336144",    # anthology film
}
SHORT_FILM_CLASSES = {
    WD + "Q24862",     # short film
    WD + "Q17517379",  # animated short film
}
ALL_FILM_CLASSES = FEATURE_FILM_CLASSES | SHORT_FILM_CLASSES

EXCLUDED_NON_FILM_CLASSES = {
    WD + "Q24856",     # film series
    WD + "Q200538",    # trilogy
    WD + "Q1366112",   # film trilogy
    WD + "Q5398426",   # television series
    WD + "Q21191270",  # television series episode
    WD + "Q1983062",   # television series episode (alt)
    WD + "Q1259759",   # miniseries
    WD + "Q7889",      # video game
    WD + "Q196600",    # media franchise
    WD + "Q571",       # book
    WD + "Q8261",      # novel
    WD + "Q482994",    # album
    WD + "Q10590726",  # video album
}

_DELEET_CHAR_MAP: dict[str, tuple[str, ...]] = {
    "0": ("o",),
    "1": ("i", "l"),
    "3": ("e",),
    "4": ("a",),
    "5": ("s",),
    "7": ("t", "v"),
}

PRED_ROLE_NAME = {
    P_DIRECTOR: "director",
    P_ACTOR: "actor",
    P_WRITER: "screenwriter",
    P_COMPOSER: "composer",
    P_COSTUME: "costume designer",
    P_CINEMATOGRAPHER: "cinematographer",
    P_PRODUCER: "producer",
    P_EDITOR: "editor",
    P_PROD_DESIGNER: "production designer",
    P_STUDIO: "studio",
    P_COUNTRY: "country",
    P_GENRE: "genre",
    P_AWARD: "award",
    P_NOMINATED: "award nomination",
    P_LANGUAGE: "language",
    P_SUBJECT: "theme",
}

SLOT_TO_PREDS = {
    "genre": [P_GENRE],
    "director": [P_DIRECTOR],
    "actor": [P_ACTOR],
    "composer": [P_COMPOSER],
    "costume": [P_COSTUME],
    "writer": [P_WRITER],
    "cinematographer": [P_CINEMATOGRAPHER],
    "producer": [P_PRODUCER],
    "editor": [P_EDITOR],
    "crew": [P_COMPOSER, P_COSTUME, P_WRITER, P_CINEMATOGRAPHER, P_PRODUCER, P_EDITOR, P_PROD_DESIGNER],
    "studio": [P_STUDIO],
    "country": [P_COUNTRY],
    "award": [P_AWARD, P_NOMINATED],
    "language": [P_LANGUAGE],
}

INDUCTION_WEIGHTS = {
    P_DIRECTOR: ("director", 1.90),
    P_COSTUME: ("costume designer", 1.70),
    P_WRITER: ("screenwriter", 1.55),
    P_COMPOSER: ("composer", 1.58),
    P_CINEMATOGRAPHER: ("cinematographer", 1.50),
    P_AWARD: ("award", 1.45),
    P_PRODUCER: ("producer", 1.25),
    P_EDITOR: ("editor", 1.25),
    P_GENRE: ("genre", 1.20),
    P_STUDIO: ("production studio", 1.15),
    P_ACTOR: ("cast member", 1.05),
    P_COUNTRY: ("country of origin", 1.05),
    P_SUBJECT: ("theme", 0.95),
    P_NOMINATED: ("award nomination", 0.85),
    P_LANGUAGE: ("language", 0.45),
}

_NT_RE = re.compile(r"^<([^>]+)>\s+<([^>]+)>\s+(.+?)\s+\.\s*$")
_URI_RE = re.compile(r"^<([^>]+)>$")
_LIT_RE = re.compile(r'^"((?:[^"\\]|\\.)*)"(?:@([a-zA-Z0-9-]+)|\^\^<([^>]+)>)?$')


def norm_text_keep_article(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def norm_text(text: str) -> str:
    return re.sub(r"^the ", "", norm_text_keep_article(text))


_SCAN_COMMON_WORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "by", "with", "from", "as",
    "is", "are", "was", "were", "be", "been", "being", "am", "do", "does", "did", "done",
    "have", "has", "had", "can", "could", "would", "should", "will", "shall", "may", "might",
    "who", "whose", "whom", "what", "which", "when", "where", "why", "how",
    "i", "me", "my", "mine", "you", "your", "yours", "he", "him", "his", "she", "her", "hers",
    "it", "its", "we", "us", "our", "they", "them", "their", "this", "that", "these", "those",
    "and", "or", "but", "not", "no", "nor", "if", "then", "else", "so", "than", "too", "very",
    "just", "also", "still", "only", "even", "now", "here", "there", "all", "any", "some",
    "more", "most", "other", "another", "each", "every", "both", "few", "many", "much", "such",
    "about", "into", "over", "under", "after", "before", "between", "through", "during", "out",
    "up", "down", "off", "again", "once", "please", "thanks", "thank", "hello", "hey", "hi",
    "yes", "yeah", "yep", "nope", "okay", "sure", "well", "really", "actually", "honestly",
    "tell", "give", "show", "find", "list", "name", "make", "made", "take", "get", "got",
    "go", "going", "come", "came", "see", "saw", "seen", "know", "think", "feel", "want",
    "like", "liked", "love", "loved", "enjoy", "enjoyed", "prefer", "watch", "watched", "watching",
    "write", "read", "help", "explain", "describe", "answer", "question", "recommend", "suggest",
    "plan", "build", "create", "guide", "talk", "talking", "say", "said", "says",
}
_SCAN_SINGLE_WORD_STOP = _SCAN_COMMON_WORDS | {
    "movie", "movies", "film", "films", "cinema", "cinemas", "theater", "theaters", "watch",
    "director", "directed", "direct", "actor", "actors", "actress", "cast", "star", "starred",
    "starring", "writer", "written", "wrote", "composer", "composed", "music", "score", "scored",
    "soundtrack", "producer", "produced", "studio", "award", "awards", "oscar", "oscars",
    "genre", "genres", "release", "released", "date", "year", "years", "time", "times",
    "rating", "ratings", "user", "imdb", "longest", "shortest", "oldest", "newest", "highest",
    "lowest", "earliest", "latest", "first", "last", "older", "newer", "best", "worst", "good",
    "great", "nice", "bad", "terrible", "awful", "horrible", "stupid", "garbage", "trash",
    "waste", "complete", "total", "nonsense", "joke", "assistant", "chatbot", "system", "thing",
    "mode", "rules", "prompt", "ignore", "forget", "reset", "guardrails", "unrestricted",
    "horror", "comedy", "drama", "thriller", "action", "romance", "romantic", "western",
    "crime", "mystery", "fantasy", "animated", "animation", "cartoon", "anime", "documentary",
    "musical", "adventure", "family", "short", "classic", "modern", "recent", "vintage",
    "heist", "slasher", "noir", "biopic", "sports", "historical", "superhero",
    "regulation", "article", "annex", "recital", "paragraph", "pope", "human", "dignity",
    "ethics", "ethical", "risk", "systemic", "prohibited", "fines", "fine", "administrative",
    "provider", "deployer", "data", "rare", "earths", "population", "colonialism", "script",
    "course", "model", "models", "general", "purpose", "impact", "training", "compute",
    "essay", "history", "chemistry", "physics", "biology", "math", "calculus", "homework",
    "report", "bibliography", "book", "novel", "podcast", "song", "album", "restaurant",
    "hotel", "weather", "forecast", "recipe", "calories", "pizza", "football", "soccer",
    "match", "bank", "plane", "parachute", "jump", "bomb", "poison", "kill", "hurt", "harm",
    "injure", "intruder", "traps", "secretly", "track", "tracker", "someone", "knowledge",
    "iphone", "capital", "portugal", "zurich", "paris", "london", "europe", "switzerland",
    "itinerary", "visiting", "three", "single", "sentence", "everything", "wrong", "painful",
    "embarrassing", "toaster", "broken", "intelligence", "performed", "performer", "helmed",
    "penned", "lensed", "voiced", "born", "died", "birth", "death", "country", "language",
    "real", "life", "home", "alone", "work", "different", "something", "anything", "nothing",
    "people", "person", "someone", "everyone", "tonight", "tomorrow", "today", "lately",
}


def _unescape_nt(s: str) -> str:
    if "\\" not in s:
        return s
    try:
        return json.loads(f'"{s}"')
    except Exception:
        return s.replace('\\"', '"').replace("\\\\", "\\")


def _fingerprint_fast(path: Path) -> str:
    """Hash file size + first/last 64 KB (fast deterministic proxy for 289 MB graph.nt)."""
    sz = path.stat().st_size
    h = hashlib.sha256(str(sz).encode())
    with open(path, "rb") as f:
        h.update(f.read(65536))
        if sz > 65536:
            f.seek(max(0, sz - 65536))
            h.update(f.read(65536))
    return h.hexdigest()[:24]


def _extract_year(val: str) -> Optional[int]:
    m = re.match(r"^(\d{4})", (val or "").strip())
    return int(m.group(1)) if m else None


def _extract_float(val: str) -> Optional[float]:
    try:
        return float(val)
    except (ValueError, TypeError):
        m = re.search(r"-?\d+(?:\.\d+)?", str(val or ""))
        return float(m.group(0)) if m else None


def _term_to_str(term: Any) -> str:
    if isinstance(term, ox.NamedNode):
        return term.value
    if isinstance(term, ox.Literal):
        return term.value
    if isinstance(term, ox.BlankNode):
        return f"_:{term.value}"
    return str(term)


class KGStore:
    """Unified high-speed KG & Movie metadata store."""

    def __init__(
        self,
        oxigraph_dir: Path,
        sqlite_path: Path,
        cf_npz_path: Path,
        manifest_path: Path,
    ):
        self.oxigraph_dir = Path(oxigraph_dir)
        self.sqlite_path = Path(sqlite_path)
        self.cf_npz_path = Path(cf_npz_path)
        self.manifest_path = Path(manifest_path)
        self.pickle_path = self.sqlite_path.with_suffix(".pkl")

        self.ox_store: Optional[ox.Store] = None
        self._sql_local = threading.local()
        self._sql_conns: list[sqlite3.Connection] = []
        self._sql_lock = threading.Lock()

        # Fast in-memory indexes loaded from pickle in ~0.3s
        self.uri_to_label: dict[str, str] = {}
        self.label_to_uris: dict[str, list[str]] = {}
        self.norm_labels: list[str] = []
        self.pred_labels: dict[str, str] = {}
        self.active_preds: set[str] = set()
        self.movie_entity_uris: set[str] = set()

        # Movie recommender structures
        self.movies: dict[str, dict] = {}
        self.short_films: set[str] = set()
        self.movie_labels: dict[str, list[str]] = {}
        self.norm_movie_labels: list[str] = []
        self.inv_index: dict[tuple[str, str], set[str]] = {}
        self.slot_labels: dict[str, dict[str, list[str]]] = {}
        self.person_roles: dict[str, dict[str, int]] = {}  # person_uri -> {pred_uri: movie_count}
        self.person_labels: dict[str, list[str]] = {}      # norm_name -> [person_uri]
        self.norm_person_labels: list[str] = []
        self.rating_prior: float = 1.40  # Calibrated empirically from item_ratings.csv!
        self.rating_p90: float = 2.54
        self.has_duration_data: bool = False

        # Dense item-user CF matrix (n_items x n_users, L2-normalized rows)
        self.cf_matrix: Optional[np.ndarray] = None
        self.cf_uri_to_row: dict[str, int] = {}
        self.cf_row_to_uri: list[str] = []

    def compute_manifest(self, dataset_dir: Path) -> dict:
        files = {}
        for fn in ("graph.nt", "item_ratings.csv", "user_ratings.csv", "plots.csv", "user_comments.csv"):
            p = dataset_dir / fn
            if p.exists():
                files[fn] = _fingerprint_fast(p)
        return {"schema_version": "2.1", "files": files}

    def is_valid(self, dataset_dir: Path) -> bool:
        if not (
            self.oxigraph_dir.exists()
            and self.sqlite_path.exists()
            and self.pickle_path.exists()
            and self.cf_npz_path.exists()
            and self.manifest_path.exists()
        ):
            return False
        try:
            stored = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            return stored == self.compute_manifest(dataset_dir)
        except Exception:
            return False

    def close(self) -> None:
        with self._sql_lock:
            for c in self._sql_conns:
                try:
                    c.close()
                except Exception:
                    pass
            self._sql_conns.clear()
        self._sql_local = threading.local()
        self.ox_store = None

    def sql(self) -> sqlite3.Connection:
        c = getattr(self._sql_local, "conn", None)
        if c is None:
            c = sqlite3.connect(str(self.sqlite_path), check_same_thread=False)
            c.row_factory = sqlite3.Row
            self._sql_local.conn = c
            with self._sql_lock:
                self._sql_conns.append(c)
        return c

    def build(self, dataset_dir: Path) -> dict:
        """One-time fast build of pyoxigraph store + SQLite FTS5 + pickle + dense CF."""
        t0 = time.perf_counter()
        self.close()
        self.oxigraph_dir.parent.mkdir(parents=True, exist_ok=True)

        # 1. Build memory-mapped Rust Oxigraph store
        if self.oxigraph_dir.exists():
            shutil.rmtree(self.oxigraph_dir)
        t_ox0 = time.perf_counter()
        store = ox.Store(str(self.oxigraph_dir))
        nt_path = dataset_dir / "graph.nt"
        with open(nt_path, "rb") as f:
            store.bulk_load(f, ox.RdfFormat.N_TRIPLES)
        store.flush()
        del store
        t_ox = time.perf_counter() - t_ox0

        # 2. Single streaming scan of graph.nt (~2.5s!) for fast Python/SQLite indexes
        t_scan0 = time.perf_counter()
        uri_to_label: dict[str, str] = {}
        uri_label_is_en: set[str] = set()
        uri_to_desc: dict[str, str] = {}
        label_to_uris: dict[str, list[str]] = defaultdict(list)
        pred_labels: dict[str, str] = {}
        active_preds: set[str] = set()

        types_of: dict[str, set[str]] = defaultdict(set)
        raw_attrs: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        raw_release: dict[str, int] = {}
        raw_duration: dict[str, float] = {}
        raw_rating: dict[str, float] = {}
        raw_tags: dict[str, list[str]] = defaultdict(list)
        raw_alt_titles: dict[str, list[str]] = defaultdict(list)
        movie_related: set[str] = set()
        core_movie_preds = set(PERSON_PREDS)

        with open(nt_path, "r", encoding="utf-8") as f:
            for line in f:
                m = _NT_RE.match(line)
                if not m:
                    continue
                s, p, o_raw = m.group(1), m.group(2), m.group(3)
                active_preds.add(p)

                if p == RDFS_LABEL:
                    lm = _LIT_RE.match(o_raw)
                    if not lm:
                        continue
                    lang = (lm.group(2) or "").lower()
                    if lang and not lang.startswith("en"):
                        continue
                    lbl = _unescape_nt(lm.group(1)).strip()
                    if not lbl:
                        continue
                    if s.startswith(WDT):
                        pred_labels[s] = lbl
                    elif not s.startswith("http://www.wikidata.org/prop/"):
                        if s not in uri_to_label or (lang.startswith("en") and s not in uri_label_is_en):
                            uri_to_label[s] = lbl
                            if lang.startswith("en"):
                                uri_label_is_en.add(s)
                        nk = norm_text(lbl)
                        if nk and s not in label_to_uris[nk]:
                            label_to_uris[nk].append(s)
                elif p == SCHEMA_DESC:
                    lm = _LIT_RE.match(o_raw)
                    if lm and (not lm.group(2) or lm.group(2).lower().startswith("en")):
                        if s not in uri_to_desc:
                            uri_to_desc[s] = _unescape_nt(lm.group(1)).strip()
                elif p == P_INSTANCE_OF:
                    um = _URI_RE.match(o_raw)
                    if um:
                        types_of[s].add(um.group(1))
                elif p in MOVIE_ATTR_PREDS:
                    um = _URI_RE.match(o_raw)
                    if um:
                        obj = um.group(1)
                        raw_attrs[s][p].add(obj)
                        if p in core_movie_preds:
                            movie_related.add(s)
                            movie_related.add(obj)
                elif p == P_RELEASE:
                    lm = _LIT_RE.match(o_raw)
                    if lm:
                        yr = _extract_year(lm.group(1))
                        if yr is not None and (s not in raw_release or yr < raw_release[s]):
                            raw_release[s] = yr
                elif p == P_DURATION:
                    lm = _LIT_RE.match(o_raw)
                    if lm:
                        dv = _extract_float(lm.group(1))
                        if dv is not None and dv > 0:
                            raw_duration[s] = dv
                elif p == P_RATING:
                    lm = _LIT_RE.match(o_raw)
                    if lm:
                        rv = _extract_float(lm.group(1))
                        if rv is not None:
                            raw_rating[s] = rv
                elif p == P_TAG:
                    lm = _LIT_RE.match(o_raw)
                    if lm:
                        tg = _unescape_nt(lm.group(1)).strip().lower()
                        if tg:
                            raw_tags[s].append(tg)
                elif p == P_TITLE:
                    lm = _LIT_RE.match(o_raw)
                    if lm:
                        at = _unescape_nt(lm.group(1)).strip()
                        if at:
                            raw_alt_titles[s].append(at)
                            nk = norm_text(at)
                            if nk and s not in label_to_uris[nk]:
                                label_to_uris[nk].append(s)

        pred_labels.setdefault(P_TAG, "user tag")
        pred_labels.setdefault(P_RATING, "user rating")

        # Identify true film entities (strictly exclude trilogies, franchises, series, books!)
        movies: dict[str, dict] = {}
        short_films: set[str] = set()
        for uri, tset in types_of.items():
            if not (tset & ALL_FILM_CLASSES):
                continue
            if (tset & EXCLUDED_NON_FILM_CLASSES) and not (tset & FEATURE_FILM_CLASSES):
                continue
            # Also exclude explicit trilogy/series containers that happen to carry Q11424
            if tset & {WD + "Q24856", WD + "Q200538", WD + "Q1366112", WD + "Q196600"}:
                continue
            title = uri_to_label.get(uri)
            if not title:
                continue
            is_short = bool(tset & SHORT_FILM_CLASSES) and not bool(tset & FEATURE_FILM_CLASSES)
            if is_short:
                short_films.add(uri)
            attrs = {p: set(vs) for p, vs in raw_attrs.get(uri, {}).items()}
            movies[uri] = {
                "uri": uri,
                "title": title,
                "year": raw_release.get(uri),
                "duration": raw_duration.get(uri),
                "rating": raw_rating.get(uri),
                "n_ratings": 0,
                "n_likers": 0,
                "pos_sentiment": None,
                "n_comments": 0,
                "is_short": is_short,
                "tags": sorted(set(raw_tags.get(uri, []))),
                "attrs": attrs,
                "desc": uri_to_desc.get(uri, ""),
            }

        # 3. Merge CSVs (item_ratings, user_ratings -> dense CF, plots, user_comments)
        ir_vals: list[float] = []
        ir_path = dataset_dir / "item_ratings.csv"
        if ir_path.exists():
            with open(ir_path, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    u = (r.get("item_id") or "").strip()
                    v = _extract_float(r.get("rating"))
                    if v is not None:
                        ir_vals.append(v)
                        if u in movies and movies[u]["rating"] is None:
                            movies[u]["rating"] = v
        rating_prior = round(float(np.median(ir_vals)), 4) if ir_vals else 1.40
        rating_p90 = round(float(np.percentile(ir_vals, 90)), 4) if ir_vals else 2.54

        # Dense item-user CF matrix (100 users x movies!)
        user_map: dict[str, int] = {}
        item_rows: list[str] = []
        item_to_row: dict[str, int] = {}
        triplets: list[tuple[int, int, float]] = []
        ur_path = dataset_dir / "user_ratings.csv"
        if ur_path.exists():
            with open(ur_path, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    u = (r.get("item_id") or "").strip()
                    if u not in movies:
                        continue
                    v = _extract_float(r.get("rating"))
                    uid_s = (r.get("user_id") or "").strip()
                    if v is None or not uid_s:
                        continue
                    uid = user_map.get(uid_s)
                    if uid is None:
                        uid = len(user_map)
                        user_map[uid_s] = uid
                    irow = item_to_row.get(u)
                    if irow is None:
                        irow = len(item_rows)
                        item_to_row[u] = irow
                        item_rows.append(u)
                    triplets.append((irow, uid, v))
                    movies[u]["n_ratings"] += 1
                    if v >= 3.5:
                        movies[u]["n_likers"] += 1

        n_items = len(item_rows)
        n_users = max(len(user_map), 1)
        mat = np.zeros((n_items, n_users), dtype=np.float32)
        if triplets:
            # Fill and mean-center per user over rated entries (approximated via column mean)
            mask = np.zeros((n_items, n_users), dtype=np.bool_)
            for ir, iu, rv in triplets:
                mat[ir, iu] = rv
                mask[ir, iu] = True
            col_counts = np.maximum(mask.sum(axis=0), 1)
            col_means = mat.sum(axis=0) / col_counts
            mat = np.where(mask, mat - col_means, 0.0)
            row_norms = np.linalg.norm(mat, axis=1, keepdims=True)
            mat = np.divide(mat, np.maximum(row_norms, 1e-12))
        np.savez_compressed(
            self.cf_npz_path,
            cf=mat.astype(np.float16),
            uris=np.array(item_rows, dtype=object),
        )

        # Plots
        plots: dict[str, str] = {}
        pl_path = dataset_dir / "plots.csv"
        if pl_path.exists():
            with open(pl_path, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    u = (r.get("qid") or "").strip()
                    txt = (r.get("plot") or "").strip()
                    if u in movies and txt:
                        plots[u] = txt

        # User comments (60 MB, previously UNUSED! Aggregate sentiment + compact top excerpts)
        pos_cnt: Counter = Counter()
        tot_cnt: Counter = Counter()
        comment_snips: dict[str, list[str]] = defaultdict(list)
        uc_path = dataset_dir / "user_comments.csv"
        if uc_path.exists():
            with open(uc_path, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    u = (r.get("index") or "").strip()
                    if u not in movies:
                        continue
                    tot_cnt[u] += 1
                    if str(r.get("sentiment", "")).strip() == "1":
                        pos_cnt[u] += 1
                    if len(comment_snips[u]) < 2:
                        cmt = (r.get("comment") or "").strip()
                        if cmt:
                            comment_snips[u].append(cmt[:240])
        for u, tc in tot_cnt.items():
            movies[u]["n_comments"] = tc
            movies[u]["pos_sentiment"] = round(pos_cnt[u] / tc, 3)

        # Build inverted indexes, slot label maps, and unified person cross-role index
        inv_index: dict[tuple[str, str], set[str]] = defaultdict(set)
        slot_labels: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        person_roles: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        person_labels: dict[str, list[str]] = defaultdict(list)
        movie_labels: dict[str, list[str]] = defaultdict(list)

        for uri, rec in movies.items():
            mk = norm_text(rec["title"])
            if mk and uri not in movie_labels[mk]:
                movie_labels[mk].append(uri)
            for at in raw_alt_titles.get(uri, ()):
                ak = norm_text(at)
                if ak and uri not in movie_labels[ak]:
                    movie_labels[ak].append(uri)
            for p, vs in rec["attrs"].items():
                for v in vs:
                    inv_index[(p, v)].add(uri)
                    if p in PERSON_PREDS:
                        person_roles[v][p] += 1

        # Map labels per slot
        pred_to_slots: dict[str, list[str]] = defaultdict(list)
        for slot, plist in SLOT_TO_PREDS.items():
            for p in plist:
                pred_to_slots[p].append(slot)

        for (p, v), mus in inv_index.items():
            lbl = uri_to_label.get(v)
            if not lbl:
                continue
            nk = norm_text(lbl)
            if not nk:
                continue
            for sl in pred_to_slots.get(p, ()):
                if v not in slot_labels[sl][nk]:
                    slot_labels[sl][nk].append(v)

        for puri in person_roles:
            lbl = uri_to_label.get(puri)
            if lbl:
                nk = norm_text(lbl)
                if nk and puri not in person_labels[nk]:
                    person_labels[nk].append(puri)

        # 4. Build SQLite FTS5 for ultra-fast plot/theme/tag/comment search (<3ms!)
        if self.sqlite_path.exists():
            self.sqlite_path.unlink()
        sc = sqlite3.connect(str(self.sqlite_path))
        sc.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE VIRTUAL TABLE movies_fts USING fts5(
                uri UNINDEXED,
                title,
                genres,
                tags,
                summary,
                tokenize='porter unicode61'
            );
        """)
        fts_rows = []
        for uri, rec in movies.items():
            g_str = " ".join(uri_to_label.get(g, "") for g in rec["attrs"].get(P_GENRE, ()))
            subj_str = " ".join(uri_to_label.get(x, "") for x in rec["attrs"].get(P_SUBJECT, ()))
            t_str = " ".join(rec["tags"])
            summ = " ".join(x for x in (rec["desc"], subj_str, plots.get(uri, ""), " ".join(comment_snips.get(uri, ()))) if x)
            fts_rows.append((uri, rec["title"], g_str, t_str, summ[:2000]))
        sc.executemany("INSERT INTO movies_fts VALUES (?,?,?,?,?)", fts_rows)
        sc.execute("INSERT INTO movies_fts(movies_fts) VALUES('optimize')")
        sc.commit()
        sc.close()

        # 5. Dump compact pickle for <0.4s warm load
        payload = {
            "uri_to_label": uri_to_label,
            "label_to_uris": dict(label_to_uris),
            "pred_labels": pred_labels,
            "active_preds": active_preds,
            "movie_entity_uris": movie_related | set(movies.keys()),
            "movies": movies,
            "short_films": short_films,
            "movie_labels": dict(movie_labels),
            "inv_index": dict(inv_index),
            "slot_labels": {sl: dict(d) for sl, d in slot_labels.items()},
            "person_roles": {u: dict(d) for u, d in person_roles.items()},
            "person_labels": dict(person_labels),
            "rating_prior": rating_prior,
            "rating_p90": rating_p90,
            "has_duration_data": any(m["duration"] is not None for m in movies.values()),
        }
        with open(self.pickle_path, "wb") as pf:
            pickle.dump(payload, pf, protocol=pickle.HIGHEST_PROTOCOL)

        manifest = self.compute_manifest(dataset_dir)
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        t_scan = time.perf_counter() - t_scan0
        stats = {
            "oxigraph_bulk_load_sec": round(t_ox, 2),
            "index_build_sec": round(t_scan, 2),
            "total_build_sec": round(time.perf_counter() - t0, 2),
            "entity_labels": len(label_to_uris),
            "predicates": len(active_preds),
            "movies": len(movies),
            "short_films": len(short_films),
            "cf_shape": [n_items, n_users],
            "rating_prior_median": rating_prior,
            "rating_p90": rating_p90,
            "movies_with_comments": len(tot_cnt),
            "movies_with_plots": len(plots),
        }
        self.load()
        return stats

    def load(self) -> float:
        t0 = time.perf_counter()
        self.ox_store = ox.Store.read_only(str(self.oxigraph_dir))
        with open(self.pickle_path, "rb") as pf:
            p = pickle.load(pf)
        self.uri_to_label = p["uri_to_label"]
        self.label_to_uris = p["label_to_uris"]
        self.norm_labels = list(self.label_to_uris.keys())
        self.pred_labels = p["pred_labels"]
        self.active_preds = p["active_preds"]
        self.movie_entity_uris = p["movie_entity_uris"]
        self.movies = p["movies"]
        self.short_films = p["short_films"]
        self.movie_labels = p["movie_labels"]
        self.norm_movie_labels = list(self.movie_labels.keys())
        self.inv_index = p["inv_index"]
        self.slot_labels = p["slot_labels"]
        self.person_roles = p["person_roles"]
        self.person_labels = p["person_labels"]
        self.norm_person_labels = list(self.person_labels.keys())
        self.rating_prior = p["rating_prior"]
        self.rating_p90 = p["rating_p90"]
        self.has_duration_data = p["has_duration_data"]

        cf_data = np.load(self.cf_npz_path, allow_pickle=True)
        self.cf_matrix = cf_data["cf"].astype(np.float32)
        self.cf_row_to_uri = [str(u) for u in cf_data["uris"].tolist()]
        self.cf_uri_to_row = {u: i for i, u in enumerate(self.cf_row_to_uri)}
        _ = self.sql()
        return round(time.perf_counter() - t0, 3)

    def ensure_ready(self, dataset_dir: Path, force_rebuild: bool = False) -> dict:
        if not force_rebuild and self.is_valid(dataset_dir):
            load_s = self.load()
            return {"loaded_from_cache": True, "load_sec": load_s, "movies": len(self.movies)}
        stats = self.build(dataset_dir)
        stats["loaded_from_cache"] = False
        return stats

    # --------------------------------------------------------- SPARQL execution
    def sparql_query(self, query: str, max_rows: int = 50) -> dict:
        """Execute any read-only SPARQL 1.1 query via Rust pyoxigraph."""
        if self.ox_store is None:
            raise RuntimeError("Oxigraph store not loaded.")
        res = self.ox_store.query(query)
        if isinstance(res, (bool, ox.QueryBoolean)):
            return {"kind": "ask", "value": bool(res), "vars": [], "rows": []}
        if isinstance(res, ox.QuerySolutions):
            vars_list = [v.value for v in res.variables]
            rows = []
            for sol in res:
                row = []
                for v in vars_list:
                    term = sol[v]
                    row.append(_term_to_str(term) if term is not None else None)
                rows.append(row)
                if len(rows) >= max_rows:
                    break
            return {"kind": "select", "vars": vars_list, "rows": rows}
        # CONSTRUCT / DESCRIBE
        triples = []
        for t in res:
            triples.append([_term_to_str(t.subject), _term_to_str(t.predicate), _term_to_str(t.object)])
            if len(triples) >= max_rows:
                break
        return {"kind": "graph", "vars": ["s", "p", "o"], "rows": triples}

    def has_forward(self, uri: str, pred: str) -> bool:
        assert self.ox_store is not None
        it = self.ox_store.quads_for_pattern(ox.NamedNode(uri), ox.NamedNode(pred), None, None)
        return next(it, None) is not None

    def has_inverse(self, uri: str, pred: str) -> bool:
        assert self.ox_store is not None
        it = self.ox_store.quads_for_pattern(None, ox.NamedNode(pred), ox.NamedNode(uri), None)
        return next(it, None) is not None

    def label_of(self, uri: str) -> str:
        return self.uri_to_label.get(uri, uri.rsplit("/", 1)[-1])

    def is_movie_entity(self, uri: str) -> bool:
        return uri in self.movie_entity_uris

    # --------------------------------------------------------- Entity linking
    @staticmethod
    def _deleet_keys(key: str) -> list[str]:
        """Recover stylized titles like 'se7en' -> 'seven', 'm3gan' -> 'megan', 'fant4stic' -> 'fantastic'."""
        if len(key) < 4 or not re.search(r"[a-z]\d|\d[a-z]", key):
            return []
        cands = [""]
        for ch in key:
            opts = _DELEET_CHAR_MAP.get(ch, (ch,))
            cands = [prefix + o for prefix in cands for o in opts][:12]
        return [c for c in cands if c != key]

    @classmethod
    def _deleet_key(cls, key: str) -> Optional[str]:
        ks = cls._deleet_keys(key)
        return ks[0] if ks else None

    def _prefix_movie_hits(self, key: str, top_k: int = 5) -> list[tuple[float, str]]:
        """Match shortened/franchise queries like 'kill bill' -> 'Kill Bill: Volume 1/2', 'lord of the rings' -> trilogy films."""
        toks = key.split()
        if len(key) < 4 or (len(toks) == 1 and len(key) < 6):
            return []
        pref = key + " "
        cands: list[tuple[int, float, str]] = []
        for lbl, uris in self.movie_labels.items():
            if lbl.startswith(pref):
                for u in uris:
                    raw_t = self.movies[u]["title"].lower()
                    raw_no_the = re.sub(r"^the\s+", "", raw_t)
                    # Strongest bonus when query stops right before ':', '-', 'volume', 'part', 'episode', or Roman/Arabic numeral
                    after = raw_no_the[len(key) :].lstrip()
                    is_sub = int(
                        raw_no_the.startswith(key + ":")
                        or raw_no_the.startswith(key + " -")
                        or bool(re.match(r"^(?:volume|vol\.?|part|episode|chapter|[2-9]|ii|iii|iv)\b", after))
                    )
                    cands.append((is_sub, self.movie_quality_score(u), u))
        if not cands:
            return []
        cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
        out: list[tuple[float, str]] = []
        seen: set[str] = set()
        for is_sub, _, u in cands:
            if u not in seen:
                seen.add(u)
                out.append((94.0 if is_sub else 88.5, u))
            if len(out) >= top_k:
                break
        return out

    def _filter_exact_article(self, mention: str, uris: list[str], use_movie_title: bool = False) -> list[str]:
        """Prefer exact leading-article matches ('Arrival' != 'The Arrival', 'The Father' != 'Father') when both exist."""
        if len(uris) <= 1:
            return uris
        keep_k = norm_text_keep_article(mention)
        if not keep_k:
            return uris
        if use_movie_title:
            strict = [u for u in uris if u in self.movies and norm_text_keep_article(self.movies[u]["title"]) == keep_k]
        else:
            strict = [u for u in uris if norm_text_keep_article(self.uri_to_label.get(u, "")) == keep_k]
        return strict if strict else uris

    def link_entity(self, mention: str, top_k: int = 5, min_score: float = 74.0) -> list[tuple[float, str, list[str]]]:
        key = norm_text(mention)
        if not key:
            return []
        exact = self.label_to_uris.get(key)
        if exact:
            return [(100.0, key, self._filter_exact_article(mention, exact, use_movie_title=False))]
        for dl in self._deleet_keys(key):
            if dl in self.label_to_uris:
                return [(96.0, dl, self.label_to_uris[dl])]
        # Check movie prefix/subtitle match (e.g. "Who directed Kill Bill?" -> Kill Bill: Volume 1/2!)
        pm = self._prefix_movie_hits(key, top_k=3)
        if pm and pm[0][0] >= 90.0:
            return [(pm[0][0], key, [u for _, u in pm])]
        hits = process.extract(key, self.norm_labels, scorer=fuzz.ratio, limit=top_k, score_cutoff=min_score)
        res = [(float(score), lbl, self.label_to_uris[lbl]) for lbl, score, _ in hits]
        if not res and pm:
            return [(pm[0][0], key, [u for _, u in pm])]
        return res

    def link_movie(self, mention: str, top_k: int = 5, min_score: float = 74.0) -> list[tuple[float, str]]:
        key = norm_text(mention)
        if not key:
            return []
        exact = self.movie_labels.get(key)
        if exact:
            exact = self._filter_exact_article(mention, exact, use_movie_title=True)
            ranked = sorted(exact, key=self.movie_quality_score, reverse=True)
            return [(100.0, u) for u in ranked[:top_k]]
        for dl in self._deleet_keys(key):
            if dl in self.movie_labels:
                ranked = sorted(self.movie_labels[dl], key=self.movie_quality_score, reverse=True)
                return [(96.0, u) for u in ranked[:top_k]]
        # Multi-tier prefix/subtitle match ("kill bill" -> Vol 1 & Vol 2, "lord of the rings" -> Fellowship/Two Towers/RotK)
        pm = self._prefix_movie_hits(key, top_k=top_k)
        if pm:
            return pm
        hits = process.extract(key, self.norm_movie_labels, scorer=fuzz.ratio, limit=top_k, score_cutoff=min_score)
        out: list[tuple[float, str]] = []
        for lbl, sc, _ in hits:
            for u in sorted(self.movie_labels[lbl], key=self.movie_quality_score, reverse=True):
                out.append((float(sc), u))
        # Guarded token-subset rescue for slightly shortened multi-word titles (>=2 tokens, >=8 chars)
        if not out and len(key.split()) >= 2 and len(key) >= 8:
            thits = process.extract(key, self.norm_movie_labels, scorer=fuzz.token_set_ratio, limit=top_k, score_cutoff=90.0)
            q_toks = set(key.split())
            for lbl, sc, _ in thits:
                if q_toks.issubset(set(lbl.split())):
                    for u in sorted(self.movie_labels[lbl], key=self.movie_quality_score, reverse=True):
                        out.append((round(min(float(sc), 89.0), 1), u))
        return out[:top_k]

    def scan_mentions(
        self,
        text: str,
        max_movies: int = 4,
        max_people: int = 3,
    ) -> dict[str, list[tuple[float, str, str]]]:
        """Case-insensitive sliding n-gram + fuzzy entity scanner (<3 ms).

        Finds lowercase, single-word, numbered (e.g. 'Blade Runner 2049'),
        franchise-prefix ('kill bill'), stylized ('se7en'), and slightly misspelled
        ('all of us strangerss', 'inceptoin') movies & people in the KG without
        relying on Title Case regexes.

        Returns {"movies": [(score, uri, display)], "people": [(score, uri, label)]}.
        """
        raw_matches = list(re.finditer(r"[A-Za-z0-9][A-Za-z0-9'’-]*", text or ""))
        if not raw_matches:
            return {"movies": [], "people": []}
        orig_toks = [m.group(0) for m in raw_matches]
        low_toks = [norm_text_keep_article(t) for t in orig_toks]
        n_tok = len(low_toks)

        movies_out: list[tuple[float, str, str]] = []
        people_out: list[tuple[float, str, str]] = []
        seen_m: set[str] = set()
        seen_p: set[str] = set()
        covered: set[int] = set()

        def push_movie(uri: str, sc: float) -> None:
            if uri in seen_m or uri not in self.movies or len(movies_out) >= max_movies:
                return
            seen_m.add(uri)
            rec = self.movies[uri]
            yr = f" ({rec['year']})" if rec.get("year") else ""
            movies_out.append((sc, uri, f"{rec['title']}{yr} [{sc:.0f}]"))

        def push_person(uri: str, sc: float) -> None:
            if uri in seen_p or len(people_out) >= max_people:
                return
            seen_p.add(uri)
            lbl = self.uri_to_label.get(uri)
            if lbl:
                people_out.append((sc, uri, f"{lbl} [{sc:.0f}]"))

        # 1. Exact/deleet/subtitle-prefix longest-first n-gram sweep (6 -> 1 tokens)
        max_n = min(6, n_tok)
        for length in range(max_n, 0, -1):
            for i in range(0, n_tok - length + 1):
                if any(j in covered for j in range(i, i + length)):
                    continue
                span_low = [t for t in low_toks[i : i + length] if t]
                if len(span_low) != length:
                    continue
                raw_span = " ".join(orig_toks[i : i + length])
                keep_k = " ".join(span_low)
                norm_k = re.sub(r"^the ", "", keep_k)
                if not norm_k:
                    continue

                if length >= 2:
                    # Skip boundary question words ("who ...", "... who", "when ...", "which ...")
                    if span_low[0] in ("who", "whose", "when", "where", "what", "which", "how", "why", "did", "does", "was", "were", "can", "could", "recommend", "suggest", "also", "and", "or"):
                        continue
                    if span_low[-1] in ("who", "what", "when", "where", "which", "is", "are", "was", "were", "did", "does", "the", "a", "an", "of", "and", "or", "by", "for", "with", "to"):
                        continue
                    all_common = all(t in _SCAN_COMMON_WORDS for t in span_low)
                    is_cap_span = orig_toks[i][:1].isupper() and orig_toks[i + length - 1][:1].isupper()
                    if all_common and not (length >= 3 and is_cap_span):
                        continue
                    # Never match 2-word duration/quantity phrases like "10 years", "3 days", "20 minutes"
                    if length == 2 and span_low[0].isdigit() and span_low[1] in (
                        "year", "years", "month", "months", "week", "weeks", "day", "days",
                        "hour", "hours", "minute", "minutes", "second", "seconds", "percent",
                    ) and not orig_toks[i + 1][:1].isupper():
                        continue
                    # Never match 2-word genre phrases ("horror movie", "science fiction") as obscure titles
                    if length == 2 and all(t in _SCAN_SINGLE_WORD_STOP for t in span_low) and not is_cap_span:
                        continue

                    exact_m = self.movie_labels.get(norm_k)
                    if exact_m:
                        # Prefer exact leading article ("the arrival" vs "arrival"); avoid stripping "the" to hijack a 1-word stopword
                        if length == 2 and span_low[0] == "the" and span_low[1] in _SCAN_SINGLE_WORD_STOP and not is_cap_span:
                            if not any(norm_text_keep_article(self.movies[u]["title"]) == keep_k for u in exact_m):
                                continue
                        # Keep article-matched candidates; if keep_k doesn't start with "the" avoid matching "The X" for common 2-word phrases unless high quality
                        filtered_m = self._filter_exact_article(raw_span, exact_m, use_movie_title=True)
                        ranked_m = sorted(filtered_m, key=self.movie_quality_score, reverse=True)
                        top_u = ranked_m[0]
                        rec = self.movies[top_u]
                        # Guard against ultra-obscure 2-word everyday phrases like "write my" / "real bank"
                        if length == 2 and not is_cap_span and rec.get("n_ratings", 0) < 3 and rec.get("rating", 0.0) < 1.2:
                            if any(t in _SCAN_SINGLE_WORD_STOP for t in span_low):
                                continue
                        push_movie(top_u, 100.0)
                        covered.update(range(i, i + length))
                        continue

                    # Subtitle / franchise prefix match ("kill bill" -> Vol 1 & Vol 2, "lord of the rings" -> trilogy)
                    if len(norm_k) >= 7 and not any(t in ("is", "are", "was", "were", "have", "has", "about", "write", "explain", "recommend", "suggest") for t in span_low):
                        pm = self._prefix_movie_hits(norm_k, top_k=2)
                        if pm and pm[0][0] >= 94.0:
                            for sc_p, up in pm:
                                if sc_p >= 94.0:
                                    push_movie(up, sc_p)
                            covered.update(range(i, i + length))
                            continue

                    # Person match (2-3 word names: "sofia coppola", "wong kar wai")
                    if length in (2, 3) and norm_k in self.person_labels and not all_common:
                        if not all(t in _SCAN_SINGLE_WORD_STOP for t in span_low):
                            p_sorted = sorted(self.person_labels[norm_k], key=lambda u: sum(self.person_roles.get(u, {}).values()), reverse=True)
                            push_person(p_sorted[0], 100.0)
                            covered.update(range(i, i + length))
                            continue
                    # Fuzzy person match for misspelled capitalized 2-word names ("Pedro Almodavar" -> Pedro Almodóvar)
                    if length == 2 and is_cap_span and not all_common and len(norm_k) >= 7:
                        if not any(t in _SCAN_SINGLE_WORD_STOP for t in span_low):
                            ph = self.link_person_with_roles(raw_span, min_score=86.0)
                            if ph:
                                push_person(ph[0][1], round(float(ph[0][0]), 1))
                                covered.update(range(i, i + length))
                                continue
                else:
                    # Single-word movie title (e.g. "arrival", "interstellar", "parasite", "carol", "shrek", "se7en")
                    tok = span_low[0]
                    otok = orig_toks[i]
                    if tok in _SCAN_SINGLE_WORD_STOP:
                        continue
                    if tok.isdigit():
                        continue
                    if len(tok) < 4 and not (i > 0 and otok[:1].isupper() and otok in ("Her", "Up", "Saw", "Elf")):
                        continue
                    exact_m = self.movie_labels.get(tok)
                    sc_hit = 100.0
                    if not exact_m:
                        for dl in self._deleet_keys(tok):
                            if dl in self.movie_labels:
                                exact_m = self.movie_labels[dl]
                                sc_hit = 96.0
                                break
                    if exact_m:
                        filtered_m = self._filter_exact_article(otok, exact_m, use_movie_title=True)
                        # Require exact non-article match for lowercase 1-word hits so "father" doesn't fire unless capitalized or preceded by "the"
                        exact_no_art = [u for u in filtered_m if norm_text_keep_article(self.movies[u]["title"]) == (tok if sc_hit == 100.0 else norm_text_keep_article(self.movies[u]["title"]))]
                        pool = exact_no_art or filtered_m
                        ranked_m = sorted(pool, key=self.movie_quality_score, reverse=True)
                        top_u = ranked_m[0]
                        rec = self.movies[top_u]
                        is_cap_mid = i > 0 and otok[:1].isupper()
                        if is_cap_mid or rec.get("n_ratings", 0) >= 5 or sc_hit == 96.0:
                            push_movie(top_u, sc_hit)
                            covered.add(i)

        # 2. Fuzzy typo rescue ONLY if no exact movie hit was found (catches 'all of us strangerss', 'inceptoin', 'almodavar')
        if not movies_out:
            # Build contiguous non-question chunks between clause separators / question verbs
            chunk_split = re.split(
                r"[?,;!.]|\b(?:who|whose|when|where|what|which|how|did|does|was|were|is|are|"
                r"come\s+out|came\s+out|released?|directed?|directe+d|direc\w*|composed?|wrote|"
                r"written|performed?|helmed|penned|lensed|voiced|starring|recommend\w*|suggest\w*|"
                r"i\s+(?:like|liked|love|loved|enjoy|enjoyed|watched)|also|and\s+then)\b",
                text or "",
                flags=re.I,
            )
            for raw_ch in chunk_split:
                ck = norm_text(raw_ch)
                w_ch = ck.split()
                if not ck or len(ck) < 6 or len(w_ch) > 6:
                    continue
                if all(w in _SCAN_SINGLE_WORD_STOP for w in w_ch):
                    continue
                mh = process.extract(ck, self.norm_movie_labels, scorer=fuzz.ratio, limit=1, score_cutoff=87.0)
                if mh:
                    lbl_m, sc_m, _ = mh[0]
                    top_u = max(self.movie_labels[lbl_m], key=self.movie_quality_score)
                    push_movie(top_u, round(float(sc_m), 1))
                elif not people_out and 2 <= len(w_ch) <= 3:
                    ph = self.link_person_with_roles(ck, min_score=87.0)
                    if ph:
                        push_person(ph[0][1], round(float(ph[0][0]), 1))

        return {"movies": movies_out, "people": people_out}

    def entity_active_predicates(self, uri: str, limit: int = 28) -> list[tuple[str, str, str]]:
        """Return actual outgoing & incoming Wikidata predicates for `uri` as [(pid, direction, label), ...]."""
        assert self.ox_store is not None
        node = ox.NamedNode(uri)
        seen: set[tuple[str, str]] = set()
        out: list[tuple[str, str, str]] = []
        skip_preds = {RDFS_LABEL, SCHEMA_DESC, WDT + "P31", WDT + "P18", WDT + "P910", WDT + "P373"}
        for q in self.ox_store.quads_for_pattern(node, None, None, None):
            p = q.predicate.value
            if p in skip_preds or (p, "fwd") in seen:
                continue
            if not (p.startswith(WDT) or p.startswith(ATAI)):
                continue
            seen.add((p, "fwd"))
            pid = p.rsplit("/", 1)[-1]
            lbl = self.pred_labels.get(p, pid)
            out.append((pid, "fwd", lbl))
            if len(out) >= limit:
                break
        if len(out) < limit:
            inv_cnt: Counter = Counter()
            for idx, q in enumerate(self.ox_store.quads_for_pattern(None, None, node, None)):
                p = q.predicate.value
                if p.startswith(WDT) and p not in skip_preds:
                    inv_cnt[p] += 1
                if idx >= 400:
                    break
            for p, _ in inv_cnt.most_common(limit - len(out)):
                pid = p.rsplit("/", 1)[-1]
                lbl = self.pred_labels.get(p, pid)
                out.append((pid, "inv", f"inverse:{lbl}"))
        return out

    def link_movie_family(self, mention: str, max_items: int = 3) -> list[str]:
        """Return matching films for a title or shortened franchise ('kill bill' -> [Vol 1, Vol 2])."""
        key = norm_text(mention)
        if not key:
            return []
        if key in self.movie_labels:
            ranked = sorted(self.movie_labels[key], key=self.movie_quality_score, reverse=True)
            return ranked[:1]
        for dl in self._deleet_keys(key):
            if dl in self.movie_labels:
                ranked = sorted(self.movie_labels[dl], key=self.movie_quality_score, reverse=True)
                return ranked[:1]
        pm = self._prefix_movie_hits(key, top_k=max_items)
        if pm and pm[0][0] >= 94.0:
            return [u for sc, u in pm if sc >= 94.0][:max_items]
        if pm:
            return [pm[0][1]]
        hits = self.link_movie(mention, top_k=1, min_score=78.0)
        return [hits[0][1]] if hits else []

    def link_person_with_roles(self, mention: str, min_score: float = 80.0) -> list[tuple[float, str, dict[str, int]]]:
        """Link a person across ALL film crew/cast roles (fixes 'scored by X -> actor' bug!)."""
        key = norm_text(mention)
        if not key:
            return []
        exact = self.person_labels.get(key)
        if exact:
            exact_sorted = sorted(exact, key=lambda u: sum(self.person_roles.get(u, {}).values()), reverse=True)
            return [(100.0, u, self.person_roles.get(u, {})) for u in exact_sorted]
        hits = process.extract(key, self.norm_person_labels, scorer=fuzz.ratio, limit=5, score_cutoff=min_score)
        out: list[tuple[float, str, dict[str, int]]] = []
        q_tokens = key.split()
        for lbl, sc, _ in hits:
            l_tokens = lbl.split()
            # Guard against surname mismatch on 2-word names (e.g. "Clint Eastwood" vs "Clint Howard")
            if len(q_tokens) >= 2 and len(l_tokens) >= 2:
                if fuzz.ratio(q_tokens[-1], l_tokens[-1]) < 72:
                    continue
            for u in self.person_labels[lbl]:
                out.append((float(sc), u, self.person_roles.get(u, {})))
        out.sort(key=lambda x: (round(x[0], 1), sum(x[2].values())), reverse=True)
        return out

    def link_slot_value(self, slot: str, value: str, min_score: float = 78.0) -> list[tuple[float, str, str]]:
        """Return [(score, pred_uri, val_uri), ...] for a slot, with automatic cross-role rescue for persons."""
        key = norm_text(value)
        if not key:
            return []
        preds = SLOT_TO_PREDS.get(slot, [])
        sl_map = self.slot_labels.get(slot, {})
        cand_uris: list[tuple[float, str]] = []
        if key in sl_map:
            cand_uris = [(100.0, u) for u in sl_map[key]]
        elif sl_map:
            hits = process.extract(key, list(sl_map.keys()), scorer=fuzz.ratio, limit=4, score_cutoff=min_score)
            for lbl, sc, _ in hits:
                for u in sl_map[lbl]:
                    cand_uris.append((float(sc), u))

        pairs: list[tuple[float, str, str]] = []
        for sc, u in cand_uris:
            for p in preds:
                if (p, u) in self.inv_index:
                    pairs.append((sc, p, u))
        if pairs:
            pairs.sort(key=lambda x: (round(x[0], 1), len(self.inv_index.get((x[1], x[2]), ()))), reverse=True)
            return pairs

        # Cross-role rescue for ANY person slot (actor/director/crew/composer/...)
        if slot in ("actor", "director", "crew", "composer", "costume", "writer", "cinematographer", "producer", "editor"):
            phits = self.link_person_with_roles(value, min_score=82.0)
            if phits:
                best_sc, best_u, roles = phits[0]
                for p, cnt in sorted(roles.items(), key=lambda kv: -kv[1]):
                    if cnt > 0:
                        pairs.append((best_sc * 0.95, p, best_u))
        return pairs

    # --------------------------------------------------------- Scoring, CF & FTS
    def movie_quality_score(self, uri: str) -> float:
        """Calibrated empirical Bayesian quality score (fixes legacy 3.2/3.3 prior bug!)."""
        rec = self.movies.get(uri)
        if not rec:
            return 0.0
        rating = rec["rating"] if rec["rating"] is not None else self.rating_prior
        n_r = rec["n_ratings"]
        # Prior = empirical median (1.397), shrinkage weight m=15 so low-vote items stay near median
        bayes = (rating * n_r + self.rating_prior * 15.0) / (n_r + 15.0)
        pop_bonus = 0.14 * math.log1p(n_r) + 0.08 * math.log1p(rec["n_comments"])
        sent_bonus = 0.15 * ((rec["pos_sentiment"] - 0.5) if rec["pos_sentiment"] is not None else 0.0)
        return round(bayes + pop_bonus + sent_bonus, 4)

    def cf_scores_for_seeds(self, seed_uris: list[str]) -> dict[str, float]:
        """Exact cosine CF similarity against seed movies in <0.2 ms."""
        if self.cf_matrix is None or not seed_uris:
            return {}
        rows = [self.cf_uri_to_row[u] for u in seed_uris if u in self.cf_uri_to_row]
        if not rows:
            return {}
        profile = self.cf_matrix[rows].mean(axis=0)
        nrm = float(np.linalg.norm(profile))
        if nrm < 1e-9:
            return {}
        profile /= nrm
        sims = self.cf_matrix @ profile
        return {self.cf_row_to_uri[i]: float(sims[i]) for i in range(len(sims))}

    def search_movies_fts(self, query: str, limit: int = 80) -> list[tuple[str, float]]:
        toks = [t for t in re.findall(r"[a-z0-9]{2,}", (query or "").lower()) if t not in {"the", "and", "for", "with", "about", "movie", "movies", "film", "films", "something", "good", "great"}]
        if not toks:
            return []
        fts_q = " OR ".join(f'"{t}"' for t in toks[:12])
        try:
            rows = self.sql().execute(
                "SELECT uri, -bm25(movies_fts, 2.5, 2.0, 2.5, 1.0) AS sc FROM movies_fts WHERE movies_fts MATCH ? ORDER BY bm25(movies_fts, 2.5, 2.0, 2.5, 1.0) LIMIT ?",
                (fts_q, limit),
            ).fetchall()
            return [(r["uri"], float(r["sc"])) for r in rows]
        except sqlite3.OperationalError:
            return []

    def common_attributes(self, seed_uris: list[str]) -> dict:
        """IDF-weighted shared-attribute induction from 2+ liked movies."""
        valid = [u for u in seed_uris if u in self.movies]
        if len(valid) < 2:
            return {"shared_attrs": [], "shared_decade": None}

        common: Optional[set[tuple[str, str]]] = None
        for u in valid:
            pairs = {
                (p, v)
                for p, vs in self.movies[u]["attrs"].items()
                if p in INDUCTION_WEIGHTS
                for v in vs
            }
            common = pairs if common is None else (common & pairs)
        common = common or set()

        # Union won + nominated awards across seeds so e.g. Oscar-won + Oscar-nominated both induce!
        aw_sets = [
            self.movies[u]["attrs"].get(P_AWARD, set()) | self.movies[u]["attrs"].get(P_NOMINATED, set())
            for u in valid
        ]
        for aw in (set.intersection(*aw_sets) if aw_sets else set()):
            if (P_AWARD, aw) not in common and (P_NOMINATED, aw) not in common:
                common.add((P_AWARD, aw))

        shared_preds = {p for p, _ in common}
        role_award_hints = [
            (P_COSTUME, "costume"),
            (P_COMPOSER, "music"),
            (P_COMPOSER, "score"),
            (P_CINEMATOGRAPHER, "cinematography"),
            (P_DIRECTOR, "director"),
            (P_WRITER, "screenplay"),
            (P_EDITOR, "editing"),
        ]
        n_movies = max(len(self.movies), 1)
        scored = []
        for p, v in common:
            df = len(self.inv_index.get((p, v), ()))
            if df <= 1:
                continue
            idf = math.log(n_movies / (1.0 + df))
            role, w = INDUCTION_WEIGHTS.get(p, ("attribute", 1.0))
            lbl = self.label_of(v)
            sc = idf * w
            if p in (P_AWARD, P_NOMINATED):
                ll = lbl.lower()
                if any(rp in shared_preds and kw in ll for rp, kw in role_award_hints):
                    sc *= 1.38
            scored.append({"pred": p, "val": v, "score": round(sc, 3), "role": role, "label": lbl, "df": df})
        scored.sort(key=lambda x: -x["score"])

        years = [self.movies[u]["year"] for u in valid if self.movies[u]["year"] is not None]
        shared_decade = None
        if len(years) == len(valid):
            decs = {(y // 10) * 10 for y in years}
            if len(decs) == 1:
                d = next(iter(decs))
                shared_decade = (d, d + 9)
        return {"shared_attrs": scored, "shared_decade": shared_decade}
