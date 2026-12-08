import csv
import itertools
import math
import os
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Optional

from rapidfuzz import fuzz, process
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDFS

WDT = "http://www.wikidata.org/prop/direct/"
WD = "http://www.wikidata.org/entity/"
ATAI = "http://ddis.ch/atai/"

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
P_RATING = ATAI + "rating"
P_TAG = ATAI + "tag"

FILM_CLASS = WD + "Q11424"
FEATURE_FILM_CLASSES = {
    WD + "Q11424",    # film
    WD + "Q202866",   # animated film
    WD + "Q506240",   # television film
    WD + "Q29168811", # animated feature film
}
SHORT_FILM_CLASSES = {
    WD + "Q24862",    # short film
    WD + "Q17517379", # animated short film
}
ALL_FILM_CLASSES = FEATURE_FILM_CLASSES | SHORT_FILM_CLASSES

# Non-film classes that occasionally carry P57/rating triples in Wikidata
EXCLUDED_NON_FILM_CLASSES = {
    WD + "Q24856",    # film series
    WD + "Q200538",   # trilogy
    WD + "Q1366112",  # film trilogy
    WD + "Q5398426",  # television series
    WD + "Q1259759",  # miniseries
    WD + "Q7889",     # video game
    WD + "Q196600",   # media franchise
    WD + "Q571",      # book
    WD + "Q8261",     # novel
}

SHORT_MINUTES_THRESHOLD = 40

SLOT_TO_PREDS = {
    "genre": [P_GENRE],
    "director": [P_DIRECTOR],
    "actor": [P_ACTOR],
    "crew": [P_COMPOSER, P_COSTUME, P_WRITER, P_CINEMATOGRAPHER, P_PRODUCER, P_EDITOR, P_PROD_DESIGNER],
    "studio": [P_STUDIO],
    "country": [P_COUNTRY],
    "award": [P_AWARD, P_NOMINATED],
    "language": [P_LANGUAGE],
    "tag": [P_TAG, P_SUBJECT],
}

PRED_TO_ROLE_NAME = {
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
}

INDUCTION_PREDS = {
    P_DIRECTOR: ("director", 1.85),
    P_COSTUME: ("costume designer", 1.65),
    P_WRITER: ("screenwriter", 1.55),
    P_COMPOSER: ("composer", 1.55),
    P_CINEMATOGRAPHER: ("cinematographer", 1.50),
    P_AWARD: ("award", 1.48),
    P_PRODUCER: ("producer", 1.25),
    P_EDITOR: ("editor", 1.25),
    P_GENRE: ("genre", 1.20),
    P_STUDIO: ("production studio", 1.15),
    P_ACTOR: ("cast member", 1.05),
    P_COUNTRY: ("country of origin", 1.05),
    P_SUBJECT: ("theme", 0.95),
    P_NOMINATED: ("award nomination", 0.85),
    P_LANGUAGE: ("language", 0.50),
}

GENRE_SYNONYMS = {
    "cartoon": "animated film",
    "cartoons": "animated film",
    "animation": "animated film",
    "animated": "animated film",
    "anime": "anime film",
    "sci fi": "science fiction film",
    "scifi": "science fiction film",
    "science fiction": "science fiction film",
    "romcom": "romantic comedy",
    "rom com": "romantic comedy",
    "horror": "horror film",
    "drama": "drama film",
    "comedy": "comedy film",
    "thriller": "thriller film",
    "action": "action film",
    "adventure": "adventure film",
    "fantasy": "fantasy film",
    "romance": "romance film",
    "romantic": "romance film",
    "crime": "crime film",
    "mystery": "mystery film",
    "western": "western film",
    "musical": "musical film",
    "war": "war film",
    "family": "family film",
    "kids": "children's film",
    "biopic": "biographical film",
    "documentary": "documentary film",
    "christmas": "Christmas film",
    "noir": "film noir",
}

GENERIC_STUDIO_WORDS = {
    "pictures", "picture", "films", "film", "studios", "studio", "productions",
    "production", "entertainment", "company", "media", "international",
    "corporation", "group", "animation", "television", "the", "and", "of",
    "distribution", "releasing", "features", "feature", "cinema", "movies",
    "inc", "ltd", "gmbh", "classics", "home", "video", "global", "world",
    "american", "new", "first", "united", "artists", "national", "general",
    "independent", "brothers", "bros",
}

PLOT_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "your", "his", "her", "their",
    "about", "into", "over", "after", "before", "when", "where", "while", "who",
    "what", "which", "will", "would", "could", "should", "movie", "movies",
    "film", "films", "story", "good", "great", "something", "some", "very",
}


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return re.sub(r"^the ", "", text)


def _tokenize_plot(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]{3,}", (text or "").lower())
    return {t for t in tokens if t not in PLOT_STOPWORDS}


def _extract_year(val: str) -> Optional[int]:
    m = re.match(r"^(\d{4})", str(val).strip())
    return int(m.group(1)) if m else None


def _extract_float(val: str) -> Optional[float]:
    s = str(val).strip()
    try:
        return float(s)
    except ValueError:
        m = re.search(r"-?\d+(?:\.\d+)?", s)
        return float(m.group(0)) if m else None


class MovieKGIndex:
    """Fast in-memory movie index built once from an rdflib.Graph + CSVs."""

    def __init__(self, graph: Graph, data_dir: Optional[str] = None, embedder=None):
        self.embedder = embedder
        self.uri_to_label: dict[str, str] = {}
        self.movies: dict[str, dict] = {}
        self.short_films: set[str] = set()
        self.inv_index: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.slot_labels: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        self.studio_word_groups: dict[str, set[str]] = defaultdict(set)
        self.movie_labels: dict[str, list[str]] = defaultdict(list)

        self.item_likers: dict[str, set[int]] = defaultdict(set)
        self.user_liked_items: dict[int, set[str]] = defaultdict(set)

        # Plot & semantic theme search structures
        self.movie_plots: dict[str, str] = {}
        self.plot_token_index: dict[str, set[str]] = defaultdict(set)
        self._blurb_emb_cache: dict[str, object] = {}

        self._build(graph)
        if data_dir:
            self._load_item_ratings(os.path.join(data_dir, "item_ratings.csv"))
            self._load_user_ratings(os.path.join(data_dir, "user_ratings.csv"))
            self._load_plots(os.path.join(data_dir, "plots.csv"))

        self._index_metadata_tokens()
        self.has_duration_data = any(m["duration"] is not None for m in self.movies.values())

    def _load_item_ratings(self, path: str):
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                uri = (row.get("item_id") or "").strip()
                if uri in self.movies:
                    val = _extract_float(row.get("rating", ""))
                    if val is not None and self.movies[uri]["rating"] is None:
                        self.movies[uri]["rating"] = val

    def _load_user_ratings(self, path: str, min_rating: float = 4.0):
        if not os.path.exists(path):
            return
        user_to_int: dict[str, int] = {}
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                uri = (row.get("item_id") or "").strip()
                if uri not in self.movies:
                    continue
                val = _extract_float(row.get("rating", ""))
                if val is None or val < min_rating:
                    continue
                raw_uid = (row.get("user_id") or "").strip()
                if not raw_uid:
                    continue
                uid = user_to_int.get(raw_uid)
                if uid is None:
                    uid = len(user_to_int)
                    user_to_int[raw_uid] = uid
                self.item_likers[uri].add(uid)
                self.user_liked_items[uid].add(uri)

    def _load_plots(self, path: str):
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                uri = (row.get("qid") or row.get("item_id") or "").strip()
                plot = (row.get("plot") or "").strip()
                if uri in self.movies and plot:
                    self.movie_plots[uri] = plot[:700]
                    for tok in _tokenize_plot(plot):
                        self.plot_token_index[tok].add(uri)

    def _index_metadata_tokens(self):
        """Also index movie titles, tags, subjects, and genres into plot_token_index."""
        for uri, rec in self.movies.items():
            bits = [rec["label"]]
            for p in (P_TAG, P_SUBJECT, P_GENRE):
                for v in rec["attrs"].get(p, ()):
                    bits.append(self.label_of(v))
            for tok in _tokenize_plot(" ".join(bits)):
                self.plot_token_index[tok].add(uri)

    def _build(self, graph: Graph):
        for s, o in graph.subject_objects(RDFS.label):
            if not isinstance(s, URIRef) or not isinstance(o, Literal):
                continue
            if o.language and not o.language.startswith("en"):
                continue
            uri = str(s)
            if uri not in self.uri_to_label:
                self.uri_to_label[uri] = str(o)

        # Collect P31 types so we exclude film series/trilogies and track short films
        entity_types: dict[str, set[str]] = defaultdict(set)
        for s, o in graph.subject_objects(URIRef(P_INSTANCE_OF)):
            entity_types[str(s)].add(str(o))

        movie_uris: set[str] = set()
        for u, ts in entity_types.items():
            if ts & ALL_FILM_CLASSES:
                movie_uris.add(u)
        for pred in (P_DIRECTOR, P_RATING, P_DURATION):
            for s in graph.subjects(URIRef(pred), None):
                u = str(s)
                if not (entity_types.get(u, set()) & EXCLUDED_NON_FILM_CLASSES):
                    movie_uris.add(u)

        filtered_uris: set[str] = set()
        for u in movie_uris:
            label = self.uri_to_label.get(u)
            if not label:
                continue
            lbl_low = label.lower()
            ts = entity_types.get(u, set())
            if lbl_low.startswith("untitled film"):
                continue
            if ts & EXCLUDED_NON_FILM_CLASSES and not (ts & FEATURE_FILM_CLASSES):
                continue
            if ("trilogy" in lbl_low or "film series" in lbl_low) and not (ts & FEATURE_FILM_CLASSES):
                continue
            filtered_uris.add(u)

        tracked_preds = set(INDUCTION_PREDS.keys()) | {P_TAG}
        pred_to_slots = defaultdict(list)
        for slot, preds in SLOT_TO_PREDS.items():
            for p in preds:
                pred_to_slots[p].append(slot)

        for uri in filtered_uris:
            label = self.uri_to_label[uri]
            ts = entity_types.get(uri, set())
            is_short = bool(ts & SHORT_FILM_CLASSES) and not bool(ts & FEATURE_FILM_CLASSES)
            if is_short:
                self.short_films.add(uri)
            self.movies[uri] = {
                "uri": uri,
                "label": label,
                "year": None,
                "duration": None,
                "rating": None,
                "is_short": is_short,
                "attrs": defaultdict(set),
            }
            nlabel = norm(label)
            if nlabel and uri not in self.movie_labels[nlabel]:
                self.movie_labels[nlabel].append(uri)

            # Fold P31 film subtypes (e.g., "animated film") into P_GENRE for better genre recall
            for t_uri in ts:
                if t_uri == FILM_CLASS:
                    continue
                t_label = self.uri_to_label.get(t_uri, "")
                if t_label and any(w in t_label.lower() for w in ("film", "movie", "animation", "anime", "cartoon")):
                    self.movies[uri]["attrs"][P_GENRE].add(t_uri)
                    self.inv_index[(P_GENRE, t_uri)].add(uri)
                    nt = norm(t_label)
                    if nt and t_uri not in self.slot_labels["genre"][nt]:
                        self.slot_labels["genre"][nt].append(t_uri)

        for s, p, o in graph:
            s_str = str(s)
            if s_str not in self.movies:
                continue
            p_str = str(p)
            rec = self.movies[s_str]

            if p_str == P_RELEASE:
                yr = _extract_year(o)
                if yr and (rec["year"] is None or yr < rec["year"]):
                    rec["year"] = yr
            elif p_str == P_DURATION:
                dur = _extract_float(o)
                if dur and dur > 0:
                    rec["duration"] = dur
            elif p_str == P_RATING:
                rat = _extract_float(o)
                if rat is not None:
                    rec["rating"] = rat
            elif p_str in tracked_preds:
                o_str = str(o)
                rec["attrs"][p_str].add(o_str)
                self.inv_index[(p_str, o_str)].add(s_str)

                val_label = self.uri_to_label.get(o_str, o_str if isinstance(o, Literal) else "")
                if val_label:
                    nval = norm(val_label)
                    if nval:
                        for slot in pred_to_slots.get(p_str, []):
                            if o_str not in self.slot_labels[slot][nval]:
                                self.slot_labels[slot][nval].append(o_str)

        # Build distinctive studio word groups (e.g. "disney" -> Walt Disney Pictures, Walt Disney Animation Studios)
        word_to_studios: dict[str, set[str]] = defaultdict(set)
        for slabel, uris in self.slot_labels["studio"].items():
            for u in uris:
                if len(self.inv_index.get((P_STUDIO, u), set())) < 3:
                    continue
                for w in set(slabel.split()):
                    if len(w) >= 4 and not w.isdigit() and w not in GENERIC_STUDIO_WORDS:
                        word_to_studios[w].add(u)
        for w, uris in word_to_studios.items():
            if len(uris) <= 12:
                self.studio_word_groups[w] = uris

        self.num_movies = max(len(self.movies), 1)
        self._movie_label_keys = list(self.movie_labels.keys())
        self._slot_label_keys = {slot: list(d.keys()) for slot, d in self.slot_labels.items()}

    # ------------------------------------------------------------------ Linking
    def link_movie_candidates(self, title: str, top_k: int = 3, min_score: int = 78) -> list[str]:
        """Return candidate movie URIs matching a title (exact, franchise prefix, or fuzzy)."""
        key = norm(title)
        if not key:
            return []

        cands: list[str] = []
        if key in self.movie_labels:
            cands.extend(self.movie_labels[key])

        if not cands and len(key) >= 4:
            prefix = key + " "
            prefix_hits = []
            for lkey, uris in self.movie_labels.items():
                if lkey.startswith(prefix):
                    for u in uris:
                        raw_lbl = self.movies[u]["label"]
                        if ":" in raw_lbl or "–" in raw_lbl or "-" in raw_lbl:
                            prefix_hits.append(u)
            if prefix_hits:
                prefix_hits.sort(key=lambda u: (self.movies[u]["year"] or 9999, -self._movie_rank_key(u)[1]))
                return prefix_hits[:top_k]

        if not cands:
            hits = process.extract(key, self._movie_label_keys, scorer=fuzz.WRatio, limit=top_k, score_cutoff=min_score)
            for lkey, score, _ in hits:
                if score >= 88 or abs(len(lkey) - len(key)) <= 6:
                    cands.extend(self.movie_labels[lkey])

        deduped = list(dict.fromkeys(cands))
        deduped.sort(key=self._movie_rank_key, reverse=True)
        return deduped[:top_k]

    def link_movie(self, title: str, min_score: int = 78) -> Optional[str]:
        cands = self.link_movie_candidates(title, top_k=1, min_score=min_score)
        return cands[0] if cands else None

    def resolve_liked_movies(self, titles: list[str]) -> list[str]:
        cand_lists = [self.link_movie_candidates(t, top_k=3) for t in titles]
        cand_lists = [c for c in cand_lists if c]
        if not cand_lists:
            return []
        if len(cand_lists) == 1:
            return [cand_lists[0][0]]

        best_combo = None
        best_score = (-1.0, -1.0)
        for combo in itertools.islice(itertools.product(*cand_lists), 30):
            if len(set(combo)) < len(combo):
                continue
            ind = self.find_common_attributes(list(combo))
            shared_score = sum(x[2] for x in ind["shared_attrs"][:3])
            pop_score = sum(self._movie_rank_key(u)[0] for u in combo)
            if (shared_score, pop_score) > best_score:
                best_score = (shared_score, pop_score)
                best_combo = list(combo)

        return best_combo if best_combo else [c[0] for c in cand_lists]

    @staticmethod
    def _person_words_compatible(query_norm: str, label_norm: str) -> bool:
        """Prevent fuzzy drift where an extra unrelated surname/word is introduced."""
        q_words = [w for w in query_norm.split() if len(w) >= 3]
        l_words = [w for w in label_norm.split() if len(w) >= 3]
        if not q_words or not l_words:
            return False
        if abs(len(q_words) - len(l_words)) > 1:
            return False
        for lw in l_words:
            if not any(fuzz.ratio(lw, qw) >= 75 for qw in q_words):
                return False
        return True

    def _link_single_slot(self, slot: str, text: str, min_score: int = 75) -> list[tuple[str, str]]:
        if slot not in SLOT_TO_PREDS or not text:
            return []
        raw_norm = norm(text)
        if not raw_norm:
            return []
        if slot == "genre" and raw_norm in GENRE_SYNONYMS:
            raw_norm = norm(GENRE_SYNONYMS[raw_norm])

        # Studio word grouping (e.g. "Disney" -> all Disney studios)
        if slot == "studio":
            if raw_norm in self.studio_word_groups:
                return [(P_STUDIO, u) for u in self.studio_word_groups[raw_norm] if (P_STUDIO, u) in self.inv_index]
            words = [w for w in raw_norm.split() if w in self.studio_word_groups]
            if words and raw_norm not in self.slot_labels["studio"]:
                grouped = set().union(*(self.studio_word_groups[w] for w in words))
                pairs = [(P_STUDIO, u) for u in grouped if (P_STUDIO, u) in self.inv_index]
                if pairs:
                    return pairs

        keys = self._slot_label_keys.get(slot, [])
        if not keys:
            return []

        matched_uris: list[str] = []
        if slot == "genre":
            for variant in (f"{raw_norm} film", raw_norm):
                if variant in self.slot_labels[slot]:
                    matched_uris.extend(self.slot_labels[slot][variant])
        elif raw_norm in self.slot_labels[slot]:
            matched_uris.extend(self.slot_labels[slot][raw_norm])

        if not matched_uris:
            is_person = slot in ("actor", "director", "crew")
            scorer = fuzz.token_sort_ratio if is_person else fuzz.WRatio
            cutoff = max(min_score, 82) if is_person else min_score
            hits = process.extract(raw_norm, keys, scorer=scorer, limit=3, score_cutoff=cutoff)
            for label_key, score, _ in hits:
                if is_person and not self._person_words_compatible(raw_norm, label_key):
                    continue
                if score >= 88 or (slot == "genre" and raw_norm in label_key) or (is_person and score >= 82):
                    matched_uris.extend(self.slot_labels[slot][label_key])
            if not matched_uris and hits and not is_person:
                matched_uris.extend(self.slot_labels[slot][hits[0][0]])

        pairs = []
        for u in dict.fromkeys(matched_uris):
            for p in SLOT_TO_PREDS[slot]:
                if (p, u) in self.inv_index:
                    pairs.append((p, u))
        return pairs

    def link_slot_value_with_role(
        self,
        slot: str,
        text: str,
        min_score: int = 75,
    ) -> tuple[list[tuple[str, str]], str]:
        """Link a slot value, falling back across person/studio roles when the LLM mislabels a role."""
        fallback_order = {
            "actor": ("actor", "crew", "director", "studio"),
            "director": ("director", "crew", "actor", "studio"),
            "crew": ("crew", "director", "actor", "studio"),
        }.get(slot, (slot,))

        for try_slot in fallback_order:
            pairs = self._link_single_slot(try_slot, text, min_score=min_score)
            if pairs:
                # Pick the most specific predicate role (e.g., "composer" instead of generic "crew")
                best_pred = max(pairs, key=lambda pv: len(self.inv_index.get(pv, set())))[0]
                role_name = PRED_TO_ROLE_NAME.get(best_pred, try_slot)
                return pairs, role_name
        return [], slot

    def link_slot_value(self, slot: str, text: str, min_score: int = 75) -> list[tuple[str, str]]:
        pairs, _ = self.link_slot_value_with_role(slot, text, min_score=min_score)
        return pairs

    # ------------------------------------------------------------------ Ranking
    def _movie_rank_key(self, uri: str) -> tuple:
        rec = self.movies[uri]
        rating = rec["rating"] if rec["rating"] is not None else 3.2
        n_likers = len(self.item_likers.get(uri, ()))
        bayesian = (rating * n_likers + 3.3 * 12.0) / (n_likers + 12.0)
        degree = sum(len(v) for v in rec["attrs"].values())
        return (round(bayesian, 4), n_likers, degree)

    def label_of(self, uri: str) -> str:
        return self.uri_to_label.get(uri, uri.rsplit("/", 1)[-1])

    # ------------------------------------------------- Common-Attribute Induction
    def find_common_attributes(self, movie_uris: list[str]) -> dict:
        valid = [u for u in movie_uris if u in self.movies]
        if len(valid) < 2:
            return {"shared_attrs": [], "shared_decade": None}

        common_pairs = None
        for u in valid:
            m_pairs = set()
            for p, vals in self.movies[u]["attrs"].items():
                if p in INDUCTION_PREDS:
                    for v in vals:
                        m_pairs.add((p, v))
            common_pairs = m_pairs if common_pairs is None else (common_pairs & m_pairs)

        award_sets = [
            self.movies[u]["attrs"].get(P_AWARD, set()) | self.movies[u]["attrs"].get(P_NOMINATED, set())
            for u in valid
        ]
        common_awards = set.intersection(*award_sets) if award_sets else set()
        for aw in common_awards:
            if (P_AWARD, aw) not in common_pairs and (P_NOMINATED, aw) not in common_pairs:
                common_pairs.add((P_AWARD, aw))

        shared_preds = {p for p, _ in (common_pairs or set())}
        role_award_hints = [
            (P_COSTUME, "costume"),
            (P_COMPOSER, "music"),
            (P_COMPOSER, "score"),
            (P_CINEMATOGRAPHER, "cinematography"),
            (P_DIRECTOR, "director"),
            (P_WRITER, "screenplay"),
            (P_EDITOR, "editing"),
        ]

        scored = []
        for p, v in (common_pairs or set()):
            df = len(self.inv_index.get((p, v), set()))
            if df <= 1:
                continue
            idf = math.log(self.num_movies / (1.0 + df))
            role_name, weight = INDUCTION_PREDS.get(p, ("attribute", 1.0))
            label = self.label_of(v)
            score = idf * weight
            if p in (P_AWARD, P_NOMINATED):
                lbl_low = label.lower()
                if any(rp in shared_preds and kw in lbl_low for rp, kw in role_award_hints):
                    score *= 1.35
            desc = f"{role_name}: {label}"
            scored.append((p, v, score, desc))

        scored.sort(key=lambda x: x[2], reverse=True)

        years = [self.movies[u]["year"] for u in valid if self.movies[u]["year"] is not None]
        shared_decade = None
        if len(years) == len(valid):
            decades = {(y // 10) * 10 for y in years}
            if len(decades) == 1:
                d = next(iter(decades))
                shared_decade = (d, d + 9)

        return {"shared_attrs": scored, "shared_decade": shared_decade}

    # --------------------------------------------------------- Filtering & Querying
    def filter_movies(
        self,
        attr_constraints: list[list[tuple[str, str]]],
        year_min: Optional[int] = None,
        year_max: Optional[int] = None,
        max_duration: Optional[float] = None,
        min_duration: Optional[float] = None,
        exclude_uris: Optional[set[str]] = None,
        exclude_attr_constraints: Optional[list[list[tuple[str, str]]]] = None,
        include_shorts: bool = False,
    ) -> list[str]:
        exclude_uris = set(exclude_uris or set())

        if exclude_attr_constraints:
            for group in exclude_attr_constraints:
                for p, v in group:
                    exclude_uris |= self.inv_index.get((p, v), set())

        if attr_constraints:
            candidates: Optional[set[str]] = None
            for group in attr_constraints:
                group_movies: set[str] = set()
                for p, v in group:
                    group_movies |= self.inv_index.get((p, v), set())
                    if p == P_AWARD:
                        group_movies |= self.inv_index.get((P_NOMINATED, v), set())
                candidates = group_movies if candidates is None else (candidates & group_movies)
                if not candidates:
                    return []
        else:
            candidates = set(self.movies.keys())

        results = []
        for u in candidates:
            if u in exclude_uris:
                continue
            rec = self.movies[u]
            if rec["is_short"] and not include_shorts and max_duration is None:
                continue
            if year_min is not None and (rec["year"] is None or rec["year"] < year_min):
                continue
            if year_max is not None and (rec["year"] is None or rec["year"] > year_max):
                continue
            if self.has_duration_data:
                if max_duration is not None and (rec["duration"] is None or rec["duration"] > max_duration):
                    continue
                if min_duration is not None and (rec["duration"] is None or rec["duration"] < min_duration):
                    continue
            results.append(u)

        results.sort(key=self._movie_rank_key, reverse=True)
        return results

    # ------------------------------------------- Semantic + Lexical Theme Ranking
    def _movie_blurb(self, uri: str) -> str:
        rec = self.movies[uri]
        genres = ", ".join(self.label_of(g) for g in list(rec["attrs"].get(P_GENRE, ()))[:4])
        tags = ", ".join(
            self.label_of(t)
            for p in (P_TAG, P_SUBJECT)
            for t in list(rec["attrs"].get(p, ()))[:5]
        )
        plot = self.movie_plots.get(uri, "")[:450]
        parts = [rec["label"]]
        if genres:
            parts.append(f"Genres: {genres}.")
        if tags:
            parts.append(f"Themes: {tags}.")
        if plot:
            parts.append(plot)
        return " ".join(parts)

    def rank_by_theme(
        self,
        candidates: list[str],
        theme_text: str,
        top_k: int = 20,
    ) -> list[str]:
        """Filter & rerank candidate movies against a free-form plot/mood/theme query."""
        if not candidates or not theme_text or not theme_text.strip():
            return candidates

        cand_set = set(candidates)
        q_tokens = _tokenize_plot(theme_text)

        lex_scores: Counter[str] = Counter()
        for tok in q_tokens:
            hits = self.plot_token_index.get(tok, set()) & cand_set
            if not hits:
                continue
            idf = math.log(self.num_movies / (1.0 + len(hits)))
            for u in hits:
                lex_scores[u] += idf

        if len(candidates) <= 220:
            pool = list(candidates)
        else:
            top_lex = [u for u, _ in lex_scores.most_common(140)]
            top_rated = [u for u in candidates[:120] if u not in set(top_lex)]
            pool = (top_lex + top_rated)[:220]

        if not pool:
            return []

        if self.embedder is not None:
            import torch
            from sentence_transformers import util

            missing = [u for u in pool if u not in self._blurb_emb_cache]
            if missing:
                blurbs = [self._movie_blurb(u) for u in missing]
                embs = self.embedder.encode(blurbs, convert_to_tensor=True, show_progress_bar=False)
                for u, emb in zip(missing, embs):
                    self._blurb_emb_cache[u] = emb

            q_emb = self.embedder.encode(theme_text, convert_to_tensor=True, show_progress_bar=False)
            pool_embs = torch.stack([self._blurb_emb_cache[u] for u in pool])
            sims = util.cos_sim(q_emb, pool_embs)[0].tolist()

            max_lex = max((lex_scores[u] for u in pool), default=0.0) or 1.0
            scored = []
            for u, sim in zip(pool, sims):
                lex_bonus = 0.12 * (lex_scores[u] / max_lex) if lex_scores[u] > 0 else 0.0
                rating_bonus = 0.04 * (self._movie_rank_key(u)[0] / 5.0)
                total = float(sim) + lex_bonus + rating_bonus
                scored.append((u, total, float(sim)))

            scored.sort(key=lambda x: x[1], reverse=True)
            good = [u for u, _, sim in scored if sim >= 0.24 or lex_scores[u] > 0]
            return good[:top_k] if good else [u for u, _, _ in scored[:min(5, len(scored))]]

        if lex_scores:
            ranked = sorted(
                lex_scores.keys(),
                key=lambda u: (lex_scores[u], self._movie_rank_key(u)),
                reverse=True,
            )
            return ranked[:top_k]
        return candidates[:top_k]

    # ---------------------------------------------------- Clarification Selector
    def _dynamic_year_split(self, candidates: list[str]) -> Optional[int]:
        """Find a clean decade boundary (preferring 2000 if balanced) that splits candidates roughly in half."""
        years = sorted(self.movies[u]["year"] for u in candidates if self.movies[u]["year"] is not None)
        if len(years) < 10:
            return None
        below_2000 = sum(1 for y in years if y < 2000) / len(years)
        if 0.25 <= below_2000 <= 0.75:
            return 2000
        median = years[len(years) // 2]
        split = int(round(median / 10.0) * 10)
        below = sum(1 for y in years if y < split) / len(years)
        return split if 0.2 <= below <= 0.8 else None

    def _top_genre_names(self, candidates: list[str], limit: int = 3) -> list[str]:
        counts = Counter()
        for u in candidates[:300]:
            for g in self.movies[u]["attrs"].get(P_GENRE, set()):
                lbl = self.label_of(g).lower()
                lbl = re.sub(r"\s+(film|movie)$", "", lbl).strip()
                if lbl and len(lbl) >= 3 and lbl not in ("feature", "short", "silent"):
                    counts[lbl] += 1
        return [name for name, _ in counts.most_common(limit)]

    def pick_clarification(
        self,
        candidates: list[str],
        active_slots: set[str],
        waived_slots: Optional[set[str]] = None,
    ) -> Optional[dict]:
        """Choose a relevant clarification question that never repeats an already-filled or waived slot."""
        blocked = set(active_slots) | set(waived_slots or set())

        # 1. Ask for genre if no genre is set yet
        if "genre" not in blocked:
            top_g = self._top_genre_names(candidates, limit=3)
            examples = ", ".join(top_g) if top_g else "drama, comedy, horror, or animation"
            return {
                "slot": "genre",
                "question": f"What genre or mood are you in the mood for (for example {examples})?",
            }

        # 2. For broad genre pools, offer a recognizable studio when it covers a good slice
        if "studio" not in blocked and "genre" in active_slots:
            studio_counts = Counter()
            for u in candidates:
                for st in self.movies[u]["attrs"].get(P_STUDIO, set()):
                    studio_counts[st] += 1
            if studio_counts:
                top_studio, count = studio_counts.most_common(1)[0]
                if 0.08 * len(candidates) <= count <= 0.75 * len(candidates):
                    label = self.label_of(top_studio)
                    if any(k in label.lower() for k in ("disney", "pixar", "ghibli", "dreamworks", "warner")):
                        extra_hint = "release era or runtime" if self.has_duration_data else "release era or theme"
                        return {
                            "slot": "studio",
                            "suggested": {
                                "pred": P_STUDIO,
                                "val_uri": top_studio,
                                "label": label,
                            },
                            "question": f"How about something produced by {label}, or do you have another preference like {extra_hint}?",
                        }

        # 3. Dynamic release-era split
        if "year" not in blocked:
            split = self._dynamic_year_split(candidates)
            if split:
                return {
                    "slot": "year",
                    "split": split,
                    "question": f"Do you prefer newer movies (from {split} onward), older classics (before {split}), or a specific decade?",
                }

        # 4. General fallback — only mention slots that are NOT already filled
        missing_prompts = []
        for s_key, label in (("actor", "actor"), ("director", "director"), ("theme", "theme"), ("year", "release period")):
            if s_key not in blocked:
                missing_prompts.append(label)
        if not missing_prompts:
            return None
        opts = ", ".join(missing_prompts[:-1]) + " or " + missing_prompts[-1] if len(missing_prompts) > 1 else missing_prompts[0]
        return {
            "slot": "general",
            "question": f"Do you have a preferred {opts} in mind to help narrow it down?",
        }

    # -------------------------------------------------- Pivot & Relaxation Finder
    def find_frequent_collaborator(
        self,
        matched_watched_uris: list[str],
        exclude_uris: set[str],
        year_min: Optional[int] = None,
        year_max: Optional[int] = None,
        max_duration: Optional[float] = None,
        min_duration: Optional[float] = None,
        excluded_collabs: Optional[set[tuple[str, str]]] = None,
        exclude_attr_constraints: Optional[list[list[tuple[str, str]]]] = None,
        exclude_person_uris: Optional[set[str]] = None,
    ) -> Optional[dict]:
        if not matched_watched_uris:
            return None
        excluded_collabs = excluded_collabs or set()
        exclude_person_uris = exclude_person_uris or set()

        collab_counts = Counter()
        for u in matched_watched_uris:
            if u not in self.movies:
                continue
            for p in (P_ACTOR, P_COMPOSER, P_WRITER, P_CINEMATOGRAPHER, P_DIRECTOR):
                for person in self.movies[u]["attrs"].get(p, set()):
                    if person not in exclude_person_uris:
                        collab_counts[(p, person)] += 1

        for (p, person), count in collab_counts.most_common(15):
            if (p, person) in excluded_collabs:
                continue
            if count < 2 and len(matched_watched_uris) >= 2:
                continue
            unseen = self.filter_movies(
                attr_constraints=[[(p, person)]],
                year_min=year_min,
                year_max=year_max,
                max_duration=max_duration,
                min_duration=min_duration,
                exclude_uris=exclude_uris,
                exclude_attr_constraints=exclude_attr_constraints,
            )
            if unseen:
                role = INDUCTION_PREDS.get(p, ("person", 1.0))[0]
                return {
                    "type": "collaborator",
                    "pred": p,
                    "val_uri": person,
                    "label": self.label_of(person),
                    "role": role,
                    "count": count,
                    "unseen_count": len(unseen),
                }
        return None

    # ------------------------------------------- Single-Movie KG Similarity Fallback
    def kg_similar_movies(
        self,
        movie_uri: str,
        exclude_uris: Optional[set[str]] = None,
        exclude_attr_constraints: Optional[list[list[tuple[str, str]]]] = None,
        limit: int = 3,
    ) -> tuple[list[str], str]:
        if movie_uri not in self.movies:
            return [], ""
        exclude = set(exclude_uris or set()) | {movie_uri}
        rec = self.movies[movie_uri]

        for d in rec["attrs"].get(P_DIRECTOR, set()):
            hits = self.filter_movies(
                attr_constraints=[[(P_DIRECTOR, d)]],
                exclude_uris=exclude,
                exclude_attr_constraints=exclude_attr_constraints,
            )
            if hits:
                return hits[:limit], f"director: {self.label_of(d)}"

        genres = list(rec["attrs"].get(P_GENRE, set()))
        if genres:
            g = genres[0]
            if rec["year"]:
                dec = (rec["year"] // 10) * 10
                hits = self.filter_movies(
                    attr_constraints=[[(P_GENRE, g)]],
                    year_min=dec,
                    year_max=dec + 9,
                    exclude_uris=exclude,
                    exclude_attr_constraints=exclude_attr_constraints,
                )
                if hits:
                    return hits[:limit], f"genre: {self.label_of(g)} from the {dec}s"
            hits = self.filter_movies(
                attr_constraints=[[(P_GENRE, g)]],
                exclude_uris=exclude,
                exclude_attr_constraints=exclude_attr_constraints,
            )
            if hits:
                return hits[:limit], f"genre: {self.label_of(g)}"

        return [], ""

    # -------------------------------------------------- Collaborative Filtering
    def cf_similar_movies(
        self,
        liked_uris: list[str],
        exclude_uris: Optional[set[str]] = None,
        limit: int = 10,
    ) -> list[tuple[str, float]]:
        exclude_uris = exclude_uris or set()
        valid = [u for u in liked_uris if u in self.item_likers]
        if not valid:
            return []

        user_overlap: Counter[int] = Counter()
        for u in valid:
            for uid in self.item_likers[u]:
                user_overlap[uid] += 1

        ranked_users = sorted(
            user_overlap.items(),
            key=lambda x: (x[1], -len(self.user_liked_items[x[0]])),
            reverse=True,
        )[:1500]

        cand_scores: Counter[str] = Counter()
        for uid, overlap in ranked_users:
            u_items = self.user_liked_items[uid]
            weight = (overlap * overlap) / math.sqrt(len(u_items))
            for m_uri in u_items:
                if m_uri not in exclude_uris:
                    cand_scores[m_uri] += weight

        scored = []
        for m_uri, raw_score in cand_scores.items():
            norm_score = raw_score / math.sqrt(len(self.item_likers[m_uri]) + 25.0)
            scored.append((m_uri, norm_score))

        scored.sort(key=lambda x: (x[1], self._movie_rank_key(x[0])), reverse=True)
        return scored[:limit]

    def cf_boost_candidates(self, candidates: list[str], liked_uris: list[str]) -> list[str]:
        if not liked_uris or len(candidates) <= 1:
            return candidates
        cf_scores = dict(self.cf_similar_movies(liked_uris, exclude_uris=set(), limit=500))
        if not cf_scores:
            return candidates
        return sorted(
            candidates,
            key=lambda u: (cf_scores.get(u, 0.0), self._movie_rank_key(u)),
            reverse=True,
        )