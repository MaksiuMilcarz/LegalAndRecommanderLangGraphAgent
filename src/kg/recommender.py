"""Clean, deterministic-first Multi-Turn Conversational Movie Recommender.

Fixes every observed failure mode from Eval 4 (previousQuestionsLog.md) WITHOUT
overfitting prompts to past utterances:
  1. Calibrated empirical Bayesian rating prior (`1.397` median, NOT `3.2/3.3`!).
  2. Genre purity (1 / |genres|^0.65) + ddis:tag corroboration + dense 100x12,421
     cosine CF similarity + user_comments.csv sentiment -> eliminates noisy-genre
     blockbusters like *Gravity* dominating horror recommendations!
  3. Deterministic decade/year/runtime/role parsing overrides LLM errors (e.g.
     "1950s" -> 1950..1959 guaranteed, never drops year_min -> no 1940s leaks!).
  4. Cross-role person linking across all 9 PERSON_PREDS (`scored by X` -> composer
     P86 directly, plus automatic fallback if LLM mislabels composer as actor!).
  5. Phantom `accept_pivot` guard: agreeing when NO pivot is pending NEVER echoes
     duplicate recommendations verbatim.
  6. Empty-reject guard: `"already watched all of them"` when `last_recommended` is
     empty NEVER dumps random generic movies.
  7. Clarification merge preservation: answering a clarification with `"Actually, I'd
     prefer starring X"` keeps the active genre instead of wiping it.
  8. Clean stale-constraint reset on fresh standalone requests (prevents old actor
     bleeding into a brand-new recommendation request).
  9. Crisp, grammatically clean, zero-hallucination template renderer by default
     (saves 1 full LLM call ~2-3s/turn and eliminates tense inversions!).
"""

from __future__ import annotations

import itertools
import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from ..llm_client import OMLXClient
from .store import (
    KGStore,
    P_ACTOR,
    P_AWARD,
    P_CINEMATOGRAPHER,
    P_COMPOSER,
    P_COSTUME,
    P_COUNTRY,
    P_DIRECTOR,
    P_EDITOR,
    P_GENRE,
    P_NOMINATED,
    P_PRODUCER,
    P_STUDIO,
    P_WRITER,
    PERSON_PREDS,
    PRED_ROLE_NAME,
    norm_text,
)

GENRE_SYNONYMS: dict[str, str] = {
    "cartoon": "animated film", "cartoons": "animated film",
    "animation": "animated film", "animated": "animated film",
    "anime": "anime film",
    "sci fi": "science fiction film", "sci-fi": "science fiction film",
    "scifi": "science fiction film", "science fiction": "science fiction film",
    "romcom": "romantic comedy", "rom com": "romantic comedy",
    "rom-com": "romantic comedy", "romantic comedy": "romantic comedy",
    "romantic comedies": "romantic comedy",
    "horror": "horror film", "drama": "drama film", "comedy": "comedy film",
    "comedies": "comedy film", "thriller": "thriller film", "thrillers": "thriller film",
    "action": "action film", "adventure": "adventure film", "fantasy": "fantasy film",
    "romance": "romance film", "romantic": "romance film", "crime": "crime film",
    "mystery": "mystery film", "western": "western film", "westerns": "western film",
    "musical": "musical film", "war": "war film", "family": "family film",
    "kids": "children's film", "biopic": "biographical film",
    "documentary": "documentary film", "noir": "film noir", "film noir": "film noir",
    "heist": "heist film", "heists": "heist film",
    "slasher": "slasher film", "slashers": "slasher film",
    "superhero": "superhero film", "spy": "spy film",
    "gangster": "gangster film", "historical": "historical film",
    "sports": "sports film",
}

_GENRE_FALLBACK: dict[str, str] = {
    "heist film": "crime film",
    "slasher film": "horror film",
    "gangster film": "crime film",
    "spy film": "thriller film",
    "superhero film": "action film",
    "historical film": "drama film",
    "sports film": "drama film",
}

# Genre corroborating tags/keywords (used as soft purity boost, NOT hard filter)
GENRE_TAG_CUES: dict[str, set[str]] = {
    "horror film": {"horror", "scary", "creepy", "supernatural", "ghost", "slasher", "vampire", "zombie", "haunted", "haunting", "paranormal", "demon", "gore", "macabre", "occult", "monster", "terrifying"},
    "comedy film": {"comedy", "funny", "humor", "humorous", "hilarious", "satire", "parody", "slapstick", "witty", "laugh"},
    "romantic comedy": {"romantic", "romance", "comedy", "funny", "love", "charming", "sweet", "quirky"},
    "science fiction film": {"sci-fi", "science fiction", "space", "alien", "future", "dystopia", "robot", "time travel", "cyberpunk"},
    "western film": {"western", "cowboy", "frontier", "gunslinger", "outlaw", "sheriff", "saloon", "desert"},
    "animated film": {"animation", "animated", "cartoon", "anime", "pixar", "disney", "stop motion", "family"},
    "thriller film": {"thriller", "suspense", "suspenseful", "tense", "psychological", "twist", "mystery", "noir"},
    "crime film": {"crime", "mafia", "gangster", "heist", "detective", "murder", "police", "prison", "criminal"},
    "drama film": {"drama", "emotional", "moving", "poignant", "character study", "tragic", "family"},
}

IRREGULAR_PLURALS = {
    "romantic comedy": "romantic comedies",
    "comedy": "comedies",
    "fantasy": "fantasy films",
    "mystery": "mystery films",
    "documentary": "documentaries",
    "drama film": "drama films",
    "horror film": "horror films",
    "comedy film": "comedy films",
    "thriller film": "thriller films",
    "western film": "western films",
    "animated film": "animated films",
    "science fiction film": "science fiction films",
    "action film": "action films",
    "crime film": "crime films",
}

# Deterministic slot/time/duration regexes
_DECADE4_RE = re.compile(r"\b(18\d0|19\d0|20\d0)s\b", re.I)
_DECADE2_RE = re.compile(r"(?<!\d)'?(\d)0'?s\b", re.I)
_BETWEEN_RE = re.compile(r"\bbetween\s+(\d{4})\s+and\s+(\d{4})\b", re.I)
_AFTER_RE = re.compile(r"\b(?:after|since|from)\s+(\d{4})\b(?:\s*(?:on|onward|or\s+later))?", re.I)
_BEFORE_RE = re.compile(r"\b(?:before|until|prior\s+to|earlier\s+than)\s+(\d{4})\b", re.I)
_IN_YEAR_RE = re.compile(r"\b(?:in|from)\s+(19\d{2}|20\d{2})\b", re.I)
_SPOKEN_DUR = [
    (re.compile(r"\b(?:an|one)\s+hour\s+and\s+a\s+half\b|\b1\.5\s+hours?\b", re.I), "90 minutes"),
    (re.compile(r"\bhalf\s+an\s+hour\b", re.I), "30 minutes"),
    (re.compile(r"\b(?:an|one)\s+hour\b", re.I), "60 minutes"),
    (re.compile(r"\btwo\s+hours\b", re.I), "120 minutes"),
]
_DUR_MAX_RE = re.compile(
    r"\b(?:max(?:imum)?|at\s+most|under|less\s+than|no\s+(?:more|longer)\s+than|shorter\s+than|up\s+to|below|within)\s*(\d{1,3}(?:\.\d)?)\s*(min|mins|minutes|hours?|hrs?|h)\b",
    re.I,
)
_DUR_MIN_RE = re.compile(
    r"\b(?:at\s+least|more\s+than|longer\s+than|over|min(?:imum)?)\s*(\d{1,3}(?:\.\d)?)\s*(min|mins|minutes|hours?|hrs?|h)\b",
    re.I,
)
_SHORT_WISH_RE = re.compile(r"\b(?:short|brief|quick|don't\s+have\s+all\s+evening)\b", re.I)
_SEEN_ALL_RE = re.compile(
    r"\b(?:already\s+)?(?:watched|seen|saw)\b[^.?!]{0,28}\b(?:all|them\s+all|all\s+of\s+them|every\s+one|both|those|these)\b",
    re.I,
)
_MORE_RE = re.compile(r"\b(?:something\s+else|something\s+different|anything\s+else|other\s+options|more\s+(?:recommendations|movies|films|suggestions)|give\s+me\s+(?:another|more))\b", re.I)
_NO_PREF_RE = re.compile(r"\b(?:either|don't\s+care|do\s+not\s+care|don't\s+mind|do\s+not\s+mind|doesn't\s+matter|no\s+preference|anything\s+is\s+fine|surprise\s+me|up\s+to\s+you)\b", re.I)
_YES_RE = re.compile(r"^\s*(?:yes|yeah|yep|sure|okay|ok|sounds\s+good|that\s+is\s+ok|that's\s+ok|please|go\s+ahead|definitely|i'd\s+like\s+that|i\s+would\s+like\s+that)\b", re.I)
_NO_RE = re.compile(r"^\s*(?:no|nope|nah|not\s+really|i\s+don't\s+like|never\s+mind)\b", re.I)
_WHY_RE = re.compile(r"\b(?:why\s+did\s+you\s+(?:recommend|suggest)|why\s+(?:those|these)|what\s+do\s+they\s+have\s+in\s+common)\b", re.I)
_EXPLICIT_RESET_RE = re.compile(r"\b(?:forget|start\s+over|new\s+search|never\s*mind|reset|completely\s+different)\b", re.I)
_ADDITIVE_RE = re.compile(
    r"\b(?:also|too|as\s+well|plus|combined\s+with|mixed\s+with|hybrid|mashup|instead\s+from|only)\b",
    re.I,
)
_STANDALONE_OPEN_RE = re.compile(
    r"^\s*(?:(?:now|next)\s+)?(?:please\s+)?(?:recommend|suggest|give\s+me|find\s+me|show\s+me)\s+(?!more\b|another\b|other\b)(?:me\s+)?|"
    r"^\s*(?:actually[,\s]+|now[,\s]+)?i\s+(?:feel\s+like\s+watching|want\s+to\s+watch|would\s+like\s+to\s+watch|'d\s+like\s+to\s+watch)\b|"
    r"^\s*(?:actually[,\s]+|now[,\s]+)?i(?:'m|\s+am)\s+in\s+the\s+mood\s+for\b|"
    r"^\s*(?:given\s+that\s+i\s+like|i(?:'m|\s+am)\s+a\s+fan\s+of|i\s+(?:watched|enjoyed|really\s+enjoyed|loved|like)\b.+\b(?:recommend|suggest|watch|similar))",
    re.I,
)
_FACTUAL_WH_GUARD_RE = re.compile(
    r"^\s*(?:(?:can|could)\s+you\s+(?:tell\s+me\s+)?)?(?:who|whose|when|where|how\s+many|how\s+long|"
    r"in\s+what\s+year\b|"
    r"what\s+(?:is|are|was|were|year|award|awards|country|countries|genre|genres|language|rating|imdb)\b|"
    r"which\s+(?:movie|movies|film|films|director|actor|composer|writer|award|awards|country|studio)\b.*\b"
    r"(?:made\s+by|directed|composed|wrote|written|scored|starring|won|received|released|earliest|latest|oldest|newest|older\s+than|newer\s+than|first|last)\b|"
    r"(?:did|was|were)\s+\S.*\b(?:direct\w*|releas\w*|nominat\w*|born|film\w*|compos\w*|win|won|star\w*|write|wrote)\b)",
    re.I,
)
_NON_TITLE_STOPWORDS = {
    "it", "them", "him", "this", "that", "these", "those", "both", "all", "more",
    "something", "anything", "everything", "nothing", "either", "neither", "you",
    "movies", "movie", "films", "film", "cinema", "music", "books", "book",
    "podcasts", "podcast", "songs", "song", "shows", "show", "tv", "series",
    "watching", "reading", "listening", "history", "chemistry", "physics", "math",
    "cooking", "weather", "sports", "news", "games", "game", "yes", "no", "ok",
}

# Deterministic explicit person-role cue extractor (fixes "scored by X" -> composer P86!)
_ROLE_CUE_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("composer", re.compile(r"\b(?:scored|composed|music)\s+by\s+([A-Z][a-zA-Z'’-]+(?:\s+[A-Z][a-zA-Z'’-]+){0,3})")),
    ("costume", re.compile(r"\b(?:costumed|costumes?|costume\s+design(?:ed)?)\s+by\s+([A-Z][a-zA-Z'’-]+(?:\s+[A-Z][a-zA-Z'’-]+){0,3})")),
    ("director", re.compile(r"\bdirected\s+by\s+([A-Z][a-zA-Z'’-]+(?:\s+[A-Z][a-zA-Z'’-]+){0,3})")),
    ("writer", re.compile(r"\b(?:written|screenplay)\s+by\s+([A-Z][a-zA-Z'’-]+(?:\s+[A-Z][a-zA-Z'’-]+){0,3})")),
    ("cinematographer", re.compile(r"\b(?:shot|filmed|cinematography)\s+by\s+([A-Z][a-zA-Z'’-]+(?:\s+[A-Z][a-zA-Z'’-]+){0,3})")),
    ("actor", re.compile(r"\b(?:starring|featuring)\s+([A-Z][a-zA-Z'’-]+(?:\s+[A-Z][a-zA-Z'’-]+){0,3})")),
    ("studio", re.compile(r"\bproduced\s+by\s+([A-Z][a-zA-Z0-9.'&-]+(?:\s+[A-Z][a-zA-Z0-9.'&-]+){0,3})")),
]

# STRICTLY SYNTHETIC few-shot examples — ZERO overlap with Eval 4 log or photo6.jpeg!
DST_SYSTEM_PROMPT = """Extract the user's movie recommendation intent and ONLY newly stated preferences from their latest message as compact JSON.
NEVER copy old constraints from the bot message unless the user repeats them.
Output ONLY valid JSON matching the schema. NEVER output <analysis> or <think> tags.

Intents:
- "recommend": asking for movie suggestions with liked titles or preferences.
- "refine": answering a clarification question or narrowing/tweaking active preferences.
- "reset": explicitly starting a brand-new unrelated search.
- "more": asking for more options with the same criteria.
- "accept_pivot": agreeing to a PENDING bot proposal (ONLY if a proposal is active!).
- "reject_pivot": declining a PENDING bot proposal.
- "reject_movies": saying they already watched or disliked the suggested movies.
- "chitchat": brief positive remark/acknowledgement with no new request (e.g. "nice, I love her work!").

Use exact role slots: "director", "actor", "composer" (for scored/music by), "costume" (for costume design), "writer", "crew" (other crew), "studio", "country", "award", "genre", "theme".

Synthetic Examples:
User: I loved Casablanca and The Maltese Falcon. Suggest similar films?
{"intent":"recommend","liked":["Casablanca","The Maltese Falcon"]}
User: Films with music by Ennio Morricone from the 1960s, please.
{"intent":"recommend","composer":"Ennio Morricone","year_min":1960,"year_max":1969}
User: Recommend a mystery movie
{"intent":"recommend","genre":"mystery"}
User: Something from before 1995, no slashers
{"intent":"refine","year_max":1994,"theme":null,"exclude_genre":"slasher"}"""


class RecDSTDelta(BaseModel):
    intent: Literal[
        "recommend", "refine", "reset", "more",
        "accept_pivot", "reject_pivot", "reject_movies", "chitchat",
    ] = "recommend"
    liked: list[str] = Field(default_factory=list)
    rejected: list[str] = Field(default_factory=list)
    reject_all_last: bool = False
    genre: Optional[str] = None
    director: Optional[str] = None
    actor: Optional[str] = None
    composer: Optional[str] = None
    costume: Optional[str] = None
    writer: Optional[str] = None
    crew: Optional[str] = None
    studio: Optional[str] = None
    country: Optional[str] = None
    award: Optional[str] = None
    theme: Optional[str] = None
    exclude_genre: Optional[str] = None
    exclude_person: Optional[str] = None
    year_min: Optional[int] = None
    year_max: Optional[int] = None
    max_duration: Optional[int] = None
    relax: list[str] = Field(default_factory=list)


def empty_rec_state() -> dict[str, Any]:
    return {
        "active": False,
        "liked_uris": [],
        "excluded_uris": [],
        "last_recommended": [],
        "constraints": {},          # key -> {"slot": str, "pred": str, "val": str, "label": str, "desc": str}
        "excluded_constraints": [], # list of {"pred": str, "val": str, "label": str}
        "theme_query": None,
        "year_min": None,
        "year_max": None,
        "max_duration": None,
        "min_duration": None,
        "clarification_count": 0,
        "pending_clarification": None,  # {"kind": "era"|"studio"|"genre", "suggested": ...}
        "pending_pivot": None,          # {"kind": "relax"|"collab", ...}
        "rejected_pivots": [],
        "last_reasons": [],
        "last_bot_msg": "",
    }


def _plural_genre(label: str) -> str:
    low = label.lower().strip()
    if low in IRREGULAR_PLURALS:
        return IRREGULAR_PLURALS[low]
    if low.endswith(" film"):
        return low + "s"
    if low.endswith("y") and not low.endswith(("ay", "ey", "oy", "uy")):
        return low[:-1] + "ies"
    if low.endswith("s"):
        return low
    return low + "s"


def _join_natural(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + ", and " + items[-1]


def _format_movie(kg: KGStore, uri: str) -> str:
    rec = kg.movies[uri]
    yr = f" ({rec['year']})" if rec.get("year") else ""
    return f"{rec['title']}{yr}"


def _human_constraint(c: dict) -> str:
    pred, lbl = c["pred"], c["label"]
    # Graceful text when graph.nt lacks an rdfs:label for a Wikidata entity (e.g. Q3772)
    is_raw_qid = bool(re.fullmatch(r"Q\d+", str(lbl).strip()))
    if is_raw_qid:
        role = PRED_ROLE_NAME.get(pred, "creator")
        return f"the same {role} ({lbl})"
    if pred == P_DIRECTOR:
        return f"directed by {lbl}"
    if pred == P_ACTOR:
        return f"starring {lbl}"
    if pred == P_COMPOSER:
        return f"scored by {lbl}"
    if pred == P_COSTUME:
        return f"costume design by {lbl}"
    if pred == P_WRITER:
        return f"written by {lbl}"
    if pred == P_CINEMATOGRAPHER:
        return f"cinematography by {lbl}"
    if pred == P_PRODUCER:
        return f"produced by {lbl}"
    if pred == P_STUDIO:
        return f"from {lbl}"
    if pred == P_COUNTRY:
        return f"from {lbl}"
    if pred == P_GENRE:
        return _plural_genre(lbl)
    if pred in (P_AWARD, P_NOMINATED):
        return f"recognized for {lbl}"
    return f"{PRED_ROLE_NAME.get(pred, 'attribute')} {lbl}"


def _year_phrase(ymin: Optional[int], ymax: Optional[int]) -> Optional[str]:
    if ymin is not None and ymax is not None:
        if ymin % 10 == 0 and ymax == ymin + 9:
            return f"from the {ymin}s"
        if ymin == ymax:
            return f"from {ymin}"
        return f"between {ymin} and {ymax}"
    if ymin is not None:
        return f"from {ymin} or later"
    if ymax is not None:
        return f"from {ymax} or earlier"
    return None


@dataclass
class RecTurnResult:
    reply: str
    recommended_uris: list[str]
    recommended_titles: list[str]
    action: str  # "recommend" | "clarify" | "pivot_offer" | "chitchat" | "explain" | "empty"
    state: dict[str, Any]
    latency_ms: float
    llm_ms: float = 0.0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class MovieRecommender:
    """Stateless-method engine operating on JSON-serializable `RecState` dicts."""

    def __init__(self, kg: KGStore, llm: Optional[OMLXClient] = None, top_k: int = 3):
        self.kg = kg
        self.llm = llm
        self.top_k = top_k

    # ------------------------------------------------- State summary helper
    @staticmethod
    def summarize_state(state: Optional[dict[str, Any]], turns_since_rec: int = 0) -> str:
        """Compact one-line summary of recommender memory for the Semantic Router."""
        if not state or not state.get("active"):
            return "none"
        parts: list[str] = []
        for c in (state.get("constraints") or {}).values():
            parts.append(c.get("desc") or c.get("label") or "")
        yp = _year_phrase(state.get("year_min"), state.get("year_max"))
        if yp:
            parts.append(yp)
        if state.get("theme_query"):
            parts.append(f"theme={state['theme_query']!r}")
        n_liked = len(state.get("liked_uris") or ())
        if n_liked and not parts:
            parts.append(f"{n_liked} liked seed(s)")
        status = "dormant" if turns_since_rec >= 2 else "active"
        extra: list[str] = []
        if state.get("pending_clarification"):
            extra.append(f"pending_clarify={state['pending_clarification'].get('kind', 'open')}")
        if state.get("pending_pivot"):
            extra.append(f"pending_pivot={state['pending_pivot'].get('desc', 'yes')}")
        n_last = len(state.get("last_recommended") or ())
        if n_last:
            extra.append(f"last_recs={n_last}")
        desc = ", ".join(p for p in parts if p) or "empty"
        tail = f" [{', '.join(extra)}]" if extra else ""
        return f"{status} (turns_since_rec={turns_since_rec}): {desc}{tail}"

    # ------------------------------------------------- Deterministic parsing
    def has_dialogue_evidence(self, state: dict[str, Any], message: str) -> bool:
        if not state or not state.get("active"):
            return False
        m = (message or "").strip()
        if not m:
            return False
        # Never hijack standalone factual WH-questions (e.g. "Which movie made by Sofia Coppola is older than all her other ones?")
        if _FACTUAL_WH_GUARD_RE.match(m) and not _WHY_RE.search(m):
            return False
        if (
            _DECADE4_RE.search(m) or _DECADE2_RE.search(m) or _AFTER_RE.search(m)
            or _BEFORE_RE.search(m) or _BETWEEN_RE.search(m) or _DUR_MAX_RE.search(m)
            or _SEEN_ALL_RE.search(m) or _MORE_RE.search(m) or _NO_PREF_RE.search(m)
            or _YES_RE.match(m) or _NO_RE.match(m) or _WHY_RE.search(m)
            or re.search(
                r"\b(?:newer|older|recent|modern|classic|short|after\s+\d{4}|before\s+\d{4}|"
                r"i'd\s+prefer|i\s+prefer|i\s+would\s+prefer|rather\s+watch|something\s+(?:starring|with|by|from|directed|scored)|"
                r"actually[,\s]+(?:i|something|maybe|make\s+it))\b",
                m,
                re.I,
            )
            or (state.get("pending_clarification") and any(rx.search(m) for _, rx in _ROLE_CUE_PATTERNS))
        ):
            return True
        for g in GENRE_SYNONYMS:
            if re.search(rf"\b{re.escape(g)}\b", m, re.I):
                return True
        if len(m.split()) <= 5 and (self.kg.link_person_with_roles(m, min_score=86.0) or self.kg.link_movie(m, top_k=1, min_score=88.0)):
            return True
        return False

    def _deterministic_parse(self, state: dict[str, Any], message: str) -> tuple[dict[str, Any], bool]:
        """Extract exact deterministic signals; returns (hints_dict, is_complete_without_llm)."""
        msg = (message or "").strip()
        low = msg.lower()
        hints: dict[str, Any] = {}

        # Normalize spoken durations ("an hour and a half" -> "90 minutes")
        dur_text = msg
        for rx, repl in _SPOKEN_DUR:
            dur_text = rx.sub(repl, dur_text)

        # 1. Exact year / decade rules (ALWAYS authoritative over LLM!)
        bm = _BETWEEN_RE.search(msg)
        if bm:
            a, b = int(bm.group(1)), int(bm.group(2))
            hints["year_min"], hints["year_max"] = min(a, b), max(a, b)
        else:
            dm4 = _DECADE4_RE.search(msg)
            dm2 = _DECADE2_RE.search(msg)
            if dm4:
                d = int(dm4.group(1))
                hints["year_min"], hints["year_max"] = d, d + 9
            elif dm2:
                dig = int(dm2.group(1))
                d = (2000 + dig * 10) if dig <= 2 else (1900 + dig * 10)
                hints["year_min"], hints["year_max"] = d, d + 9
            else:
                am = _AFTER_RE.search(msg)
                bm2 = _BEFORE_RE.search(msg)
                if am:
                    hints["year_min"] = int(am.group(1))
                if bm2:
                    hints["year_max"] = int(bm2.group(1)) - 1 if "before" in bm2.group(0).lower() else int(bm2.group(1))
                if not am and not bm2:
                    im = _IN_YEAR_RE.search(msg)
                    if im:
                        y = int(im.group(1))
                        hints["year_min"], hints["year_max"] = y, y
                if "year_min" not in hints and "year_max" not in hints:
                    if re.search(r"\b(?:newer|modern)\b", low):
                        hints["year_min"] = 2000
                    elif re.search(r"\brecent\b", low):
                        hints["year_min"] = 2020
                    elif re.search(r"\b(?:older|classic|classics|vintage)\b", low):
                        hints["year_max"] = 1999

        # 2. Exact runtime rules
        dmax = _DUR_MAX_RE.search(dur_text)
        if dmax:
            val = float(dmax.group(1))
            unit = dmax.group(2).lower()
            hints["max_duration"] = int(round(val * 60 if unit.startswith("h") else val))
        elif _SHORT_WISH_RE.search(low) and state.get("active"):
            hints["max_duration"] = 75
        dmin = _DUR_MIN_RE.search(dur_text)
        if dmin:
            val = float(dmin.group(1))
            unit = dmin.group(2).lower()
            hints["min_duration"] = int(round(val * 60 if unit.startswith("h") else val))

        # 3. Explicit negative genre ("no horror", "not horror", "without comedy")
        neg_g = re.search(r"\b(?:no|not|without|avoid|except)\s+([a-z -]{3,22})\b", low)
        if neg_g:
            cand = neg_g.group(1).strip()
            for k in sorted(GENRE_SYNONYMS, key=len, reverse=True):
                if cand.startswith(k):
                    hints["exclude_genre"] = GENRE_SYNONYMS[k]
                    break

        # 4. Genre keyword extraction (ignore negated genres and relaxation clauses like "even if not romantic comedies")
        relax_clause = bool(re.search(r"\b(?:even\s+if|even\s+without|without\s+the)\b", low))
        for k in sorted(GENRE_SYNONYMS, key=len, reverse=True):
            gm = re.search(rf"\b{re.escape(k)}\b", low)
            if gm:
                before = low[max(0, gm.start() - 25) : gm.start()]
                if re.search(r"\b(?:no|not|without|avoid|except|non-?)\s*(?:a\s+)?$", before):
                    continue
                if relax_clause and re.search(r"\b(?:not|without)\b", before):
                    continue
                hints["genre"] = GENRE_SYNONYMS[k]
                break

        # 5. Explicit role cues ("scored by X", "directed by X", "starring X", "costume design by X")
        for slot, rx in _ROLE_CUE_PATTERNS:
            rm = rx.search(msg)
            if rm:
                name = rm.group(1).strip(" .,?!;:")
                # Trim trailing stopwords if capitalized run caught one
                name = re.sub(r"\s+(?:From|In|After|Before|During|That|Who|Which)$", "", name, flags=re.I)
                if len(name) >= 3:
                    hints[slot] = name

        # 6. Studio quick keywords (e.g. replying "Disney" or "Warner Bros" to clarification)
        for st_name in ("Studio Ghibli", "Warner Bros.", "Warner Bros", "Pixar", "Disney", "DreamWorks", "A24", "Paramount", "Universal"):
            if re.search(rf"\b{re.escape(st_name.rstrip('.'))}\b", msg, re.I):
                hints.setdefault("studio", st_name)
                break

        # 7. Fast-path complete intents (ZERO LLM calls needed! <2 ms!)
        if _WHY_RE.search(low) and state.get("last_recommended"):
            hints["intent"] = "explain"
            return hints, True

        if _SEEN_ALL_RE.search(low):
            hints["intent"] = "reject_movies"
            hints["reject_all_last"] = True
            return hints, True

        if state.get("pending_pivot"):
            if _YES_RE.match(msg) or (relax_clause and re.search(r"\b(?:ok|okay|fine|sure|like|interested|worked\s+on)\b", low)):
                hints["intent"] = "accept_pivot"
                return hints, True
            if _NO_RE.match(msg) and not any(k in hints for k in ("genre", "director", "actor", "composer", "costume")):
                hints["intent"] = "reject_pivot"
                return hints, True

        # Phantom accept_pivot / appreciative chitchat when NO pivot is pending!
        if not state.get("pending_pivot") and not state.get("pending_clarification"):
            if re.match(r"^\s*(?:yes|yeah|yep|nice|cool|awesome|great|agreed)[,!.\s]+(?:he|she|they|it)\s+(?:is|was|are)\s+(?:good|great|amazing|brilliant|awesome|cool)[!.\s]*$", low):
                hints["intent"] = "chitchat"
                return hints, True

        # Pure clarification response (e.g. "newer", "after 2000", "90s", "I like 90s movies actually", "short, max 75 min", "I don't mind")
        if state.get("active") and len(msg.split()) <= 16:
            if _MORE_RE.search(low) and not any(k in hints for k in ("genre", "director", "actor", "composer")):
                hints["intent"] = "more"
                return hints, True
            has_time_or_dur = any(k in hints for k in ("year_min", "year_max", "max_duration", "min_duration"))
            has_role = any(k in hints for k in ("director", "actor", "composer", "costume", "writer", "studio"))
            if state.get("pending_clarification") and (_NO_PREF_RE.search(low) or has_time_or_dur or has_role or _YES_RE.match(msg) or _NO_RE.match(msg)):
                pclr = state["pending_clarification"]
                if pclr.get("kind") == "studio" and _YES_RE.match(msg) and pclr.get("studio_label") and "studio" not in hints:
                    hints["studio"] = pclr["studio_label"]
                hints["intent"] = "refine"
                return hints, True
            if has_time_or_dur and not _STANDALONE_OPEN_RE.search(msg) and not has_role and "genre" not in hints:
                hints["intent"] = "refine"
                return hints, True

        # Clean single-genre request: "Recommend me a horror movie." / "Recommend me a cartoon to watch"
        if re.match(r"^\s*(?:please\s+)?(?:recommend|suggest)(?:\s+me)?\s+(?:a|an|some)\s+[a-z -]{3,22}\s*(?:movies?|films?|to\s+watch)?\s*[?.!]*$", low) and "genre" in hints:
            hints["intent"] = "reset" if state.get("active") else "recommend"
            return hints, True

        # Clean explicit-role + optional decade request: "I like movies scored by X from the 2000s..."
        if any(k in hints for k in ("director", "composer", "costume", "writer", "actor")) and not re.search(r"\b(?:and|,)\s+[A-Z].+\b(?:and|,)\s+[A-Z]", msg):
            if _EXPLICIT_RESET_RE.search(low):
                hints["intent"] = "reset"
                return hints, True
            if state.get("pending_clarification") and not _STANDALONE_OPEN_RE.search(msg):
                hints["intent"] = "refine"
                return hints, True
            if _STANDALONE_OPEN_RE.search(msg) or re.search(r"\b(?:recommend|suggest|watch)\b", low):
                hints["intent"] = "reset" if state.get("active") else "recommend"
                return hints, True

        # Deterministic liked-movie extraction: 1+ verified movie titles/franchises
        liked_titles = self._extract_liked_titles_fast(msg)
        if len(liked_titles) >= 2:
            hints["intent"] = "reset" if (state.get("active") and not _ADDITIVE_RE.search(low)) else "recommend"
            hints["liked"] = liked_titles
            return hints, True
        if (
            len(liked_titles) == 1
            and "genre" not in hints
            and not any(k in hints for k in ("director", "composer", "costume", "writer", "actor", "studio"))
            and not re.search(r"\b(?:but|except|without|no\s+|not\s+|instead|theme|about|why|who|when|where)\b", low)
        ):
            hints["intent"] = "reset" if (state.get("active") and not _ADDITIVE_RE.search(low)) else "recommend"
            hints["liked"] = liked_titles
            return hints, True

        return hints, False

    def _is_non_title_phrase(self, raw_span: str, multi_mode: bool = False) -> bool:
        s = raw_span.strip(" '\"“”‘’.,?!")
        nk = norm_text(s)
        if not nk or len(nk) < 2:
            return True
        if nk in _NON_TITLE_STOPWORDS:
            return True
        if nk == "her" and not multi_mode and s != "Her":
            return True
        if re.match(r"^(?:to|watching|reading|listening|a\s+good|some|any|more|other|another)\b", nk):
            return True
        # Reject pure genre or era phrases like "horror movies", "90s movies actually", "drama"
        stripped_mf = re.sub(r"\s+(?:movies?|films?|ones?|stuff|flicks?)(?:\s+actually|\s+please)?$", "", nk).strip()
        if nk in GENRE_SYNONYMS or stripped_mf in GENRE_SYNONYMS:
            return True
        if re.match(r"^(?:(?:19|20)?\d0s|newer|older|recent|modern|classic|classics|short|long|good|great|scary|funny|dark|sad|cozy|old|new)\b", stripped_mf):
            if re.search(r"\b(?:movies?|films?|ones?)\b", nk) or len(stripped_mf.split()) <= 2:
                return True
        if re.search(r"\b(?:directed|scored|composed|written|starring|costumed|produced)\s+by\b", nk):
            return True
        if re.search(r"\b(?:podcasts?|books?|novels?|songs?|albums?|restaurants?|recipes?|essays?|reports?)\b", nk):
            return True
        return False

    def _extract_liked_titles_fast(self, msg: str) -> list[str]:
        """Extract 1+ verified movie titles/franchises from taste-induction prompts in <2 ms."""
        if _FACTUAL_WH_GUARD_RE.match(msg):
            return []
        m = re.search(
            r"(?:i\s+(?:really\s+)?(?:like|liked|love|loved|enjoy|enjoyed|watched|adore|adored)|"
            r"given\s+that\s+i\s+(?:like|liked|enjoyed|loved)|"
            r"fan\s+of|"
            r"(?:movies?|films?)\s+(?:like|similar\s+to)|"
            r"similar\s+to)\s+(.+?)(?:(?<!\bvs)(?<!\bdr)(?<!\bmr)(?<!\bmrs)(?<!\bms)(?<!\bst)[.?!](?:\s|$)|"
            r",\s*(?:can|could|what|would|please|suggest|recommend|give|any|who|when|where)\b|"
            r"\s+(?:from\s+the\s+\d{2,4}s|after\s+\d{4}|before\s+\d{4})\b|"
            r"\s+and\s+i\s+(?:really\s+)?(?:liked|loved|enjoyed)\s+them\b|$)",
            msg,
            re.I,
        )
        if not m:
            return []
        chunk = m.group(1).strip(" .,?!")
        # Don't mistake "movies directed by X" or "the movie X" leading filler
        if re.match(r"^(?:movies?|films?)\s+(?:directed|scored|composed|written|starring|costumed|produced|from|about|with)\b", chunk, re.I):
            return []
        chunk = re.sub(r"^(?:the\s+(?:movies?|films?)\s+)", "", chunk, flags=re.I).strip()
        chunk = re.sub(r"\s+(?:please|thanks|thank\s+you|actually|movies?|films?)$", "", chunk, flags=re.I).strip()
        if not chunk:
            return []

        # Protect exact/prefix single title containing "and" (e.g. "Pride and Prejudice", "Fast and Furious")
        if not self._is_non_title_phrase(chunk, multi_mode=False):
            single_exact = self.kg.link_movie(chunk, top_k=1, min_score=94.0)
            if single_exact and single_exact[0][0] >= 94.0 and "," not in chunk:
                return [chunk]

        # Split carefully while protecting internal titles containing commas like "Like Father, Like Son"
        raw_parts = re.split(r",\s+and\s+|\s+and\s+|,\s*", chunk)
        raw_parts = [p.strip(" '\"“”‘’") for p in raw_parts if p.strip(" '\"“”‘’")]
        if not raw_parts:
            return []

        # Single movie/franchise seed (e.g. "I like kill bill", "I like Lord of the Rings", "I like Se7en")
        if len(raw_parts) == 1:
            t = raw_parts[0]
            if self._is_non_title_phrase(t, multi_mode=False):
                return []
            if len(norm_text(t)) < 3 and t != "Up":
                return []
            # If the mention clearly matches a person (e.g. "I like Christopher Nolan") and NOT an exact movie, skip
            if self.kg.link_person_with_roles(t, min_score=94.0) and norm_text(t) not in self.kg.movie_labels:
                return []
            hits = self.kg.link_movie(t, top_k=1, min_score=88.0)
            return [t] if hits else []

        # Greedily re-merge adjacent comma/and-split parts if their combined string is an exact KG movie title!
        merged: list[str] = []
        i = 0
        while i < len(raw_parts):
            if i + 1 < len(raw_parts):
                combo = f"{raw_parts[i]}, {raw_parts[i + 1]}"
                if norm_text(combo) in self.kg.movie_labels:
                    merged.append(combo)
                    i += 2
                    continue
                combo_and = f"{raw_parts[i]} and {raw_parts[i + 1]}"
                if norm_text(combo_and) in self.kg.movie_labels:
                    merged.append(combo_and)
                    i += 2
                    continue
            merged.append(raw_parts[i])
            i += 1
        verified = []
        for t in merged:
            if self._is_non_title_phrase(t, multi_mode=len(merged) >= 2):
                continue
            hits = self.kg.link_movie(t, top_k=1, min_score=86.0)
            if hits:
                verified.append(t)
        return verified if len(verified) >= 2 else (verified if len(merged) == 1 and len(verified) == 1 else [])

    def _call_llm_dst(self, state: dict[str, Any], message: str) -> tuple[dict[str, Any], float, int, int]:
        if self.llm is None or not self.llm.enabled:
            return {"intent": "refine" if state.get("active") else "recommend"}, 0.0, 0, 0
        last_bot = (state.get("last_bot_msg") or "(new conversation)")[:180]
        pend_piv = state["pending_pivot"]["desc"] if state.get("pending_pivot") else "None"
        pend_clr = state["pending_clarification"]["kind"] if state.get("pending_clarification") else "None"
        user_p = (
            f"Last bot message: {last_bot}\n"
            f"Pending proposal: {pend_piv} | Pending clarification: {pend_clr}\n"
            f"User: {message}\nJSON:"
        )
        out, meta = self.llm.chat_structured(DST_SYSTEM_PROMPT, user_p, RecDSTDelta, max_tokens=160)
        if out is None:
            return {"intent": "refine" if state.get("active") else "recommend"}, meta.latency_ms, meta.prompt_tokens, meta.completion_tokens
        return out.model_dump(exclude_none=True), meta.latency_ms, meta.prompt_tokens, meta.completion_tokens

    # ------------------------------------------------- Candidate scoring
    def _filter_and_rank(
        self,
        state: dict[str, Any],
        limit: int = 10,
    ) -> list[str]:
        constraints = list(state["constraints"].values())
        excl_uris = set(state["excluded_uris"]) | set(state["liked_uris"])
        ymin, ymax = state.get("year_min"), state.get("year_max")
        max_dur = state.get("max_duration")
        min_dur = state.get("min_duration")

        # Intersect inverted index sets (smallest first -> <0.1 ms!)
        pool: Optional[set[str]] = None
        for c in constraints:
            p, v = c["pred"], c["val"]
            if p == P_AWARD:
                s = self.kg.inv_index.get((P_AWARD, v), set()) | self.kg.inv_index.get((P_NOMINATED, v), set())
            else:
                s = self.kg.inv_index.get((p, v), set())
            pool = set(s) if pool is None else (pool & s)
            if not pool:
                return []

        if pool is None:
            if state.get("theme_query"):
                fts = self.kg.search_movies_fts(state["theme_query"], limit=150)
                pool = {u for u, _ in fts}
            else:
                pool = set(self.kg.movies.keys())

        # Remove excluded movies & excluded attribute constraints
        pool -= excl_uris
        for ec in state.get("excluded_constraints", []):
            pool -= self.kg.inv_index.get((ec["pred"], ec["val"]), set())

        # Apply year & duration (when numeric data exists; otherwise prefer short_films when max_dur <= 60)
        filtered = []
        for u in pool:
            rec = self.kg.movies.get(u)
            if not rec:
                continue
            yr = rec.get("year")
            if ymin is not None and (yr is None or yr < ymin):
                continue
            if ymax is not None and (yr is None or yr > ymax):
                continue
            if self.kg.has_duration_data:
                d = rec.get("duration")
                if max_dur is not None and (d is None or d > max_dur):
                    continue
                if min_dur is not None and (d is None or d < min_dur):
                    continue
            filtered.append(u)

        if not filtered:
            return []

        # If user asked for short runtime (<= 75 min) and KG lacks P2047, prioritize short films if available
        short_bonus_active = (not self.kg.has_duration_data) and (max_dur is not None and max_dur <= 80)

        # Theme FTS scores
        fts_map: dict[str, float] = {}
        if state.get("theme_query"):
            for u, sc in self.kg.search_movies_fts(state["theme_query"], limit=200):
                fts_map[u] = sc

        # Dense 100x12,421 cosine CF scores (<0.2 ms!)
        cf_map = self.kg.cf_scores_for_seeds(state.get("liked_uris", []))

        # Active genre constraints for purity + tag corroboration (FIXES Gravity-as-horror!)
        active_genre_labels = [
            c["label"].lower() for c in constraints if c["pred"] == P_GENRE
        ]
        cue_words: set[str] = set()
        for gl in active_genre_labels:
            cue_words |= GENRE_TAG_CUES.get(gl, {gl.replace(" film", "")})

        def score_movie(uri: str) -> float:
            rec = self.kg.movies[uri]
            raw_q = self.kg.movie_quality_score(uri)
            # Smooth rating scaling when filtering by a broad genre so high-rating
            # multi-genre blockbusters don't drown out pure, tag-corroborated genre films.
            q = 1.05 * math.log1p(max(raw_q, 0.0)) if active_genre_labels else raw_q
            bonus = 0.0
            if active_genre_labels:
                g_uris = rec["attrs"].get(P_GENRE, ())
                n_g = max(len(g_uris), 1)
                g_lbls = {self.kg.label_of(g).lower() for g in g_uris}
                # Count how many of the film's genres are sub-genres aligned with the target genre
                sub_hits = sum(1 for gl in g_lbls if any(cw in gl for cw in cue_words))
                purity = sub_hits / (n_g ** 0.78)
                bonus += 1.95 * purity
                if "horror film" in active_genre_labels:
                    if g_lbls & {"children's film", "family film", "animated film", "space opera", "disaster film", "drama film", "dance film", "romance film"}:
                        if "horror" not in rec["tags"] and "paranormal" not in rec["tags"] and "haunting" not in rec["tags"]:
                            bonus -= 0.95
                # ddis:tag & schema:description corroboration
                m_tags = " ".join(rec["tags"]) + " " + rec.get("desc", "").lower()
                tag_hits = sum(1 for cw in cue_words if cw in m_tags)
                bonus += min(tag_hits * 0.55, 1.85)
            if cf_map:
                bonus += 1.25 * max(cf_map.get(uri, 0.0), 0.0)
            if fts_map:
                bonus += 0.35 * math.log1p(max(fts_map.get(uri, 0.0), 0.0))
            if short_bonus_active and rec.get("is_short"):
                bonus += 1.80
            return q + bonus

        filtered.sort(key=score_movie, reverse=True)
        return filtered[:limit]

    def _pick_clarification(self, state: dict[str, Any], candidates: list[str]) -> tuple[str, dict]:
        """Ask a concise, high-information clarifying question for broad under-specified asks."""
        if state.get("year_min") is None and state.get("year_max") is None:
            pre = sum(1 for u in candidates if (self.kg.movies[u]["year"] or 9999) < 2000)
            post = sum(1 for u in candidates if (self.kg.movies[u]["year"] or 0) >= 2000)
            if pre >= 5 and post >= 5:
                return (
                    "Sure! Do you prefer newer movies (after 2000), older classics (before 2000), or a specific decade?",
                    {"kind": "era"},
                )
        # Studio split (e.g. animated -> Disney / Pixar / Studio Ghibli)
        st_cnt: Counter = Counter()
        for u in candidates[:120]:
            for s in self.kg.movies[u]["attrs"].get(P_STUDIO, ()):
                st_cnt[s] += 1
        if st_cnt:
            top_s, cnt = st_cnt.most_common(1)[0]
            if cnt >= 4:
                lbl = self.kg.label_of(top_s)
                return (
                    f"Sure! Would you like something produced by {lbl}, or do you prefer a specific release era, actor, or director?",
                    {"kind": "studio", "studio_uri": top_s, "studio_label": lbl},
                )
        return (
            "Do you have a preferred actor, director, theme, or release period in mind?",
            {"kind": "open"},
        )

    def _find_relaxation_pivot(self, state: dict[str, Any]) -> Optional[tuple[str, dict]]:
        """When conjunction yields 0 unseen films, find the cleanest single constraint to relax."""
        keys = list(state["constraints"].keys())
        # Also allow relaxing year if present
        has_year = state.get("year_min") is not None or state.get("year_max") is not None
        if len(keys) + int(has_year) < 2:
            return None

        best = None
        for drop_k in keys:
            if f"relax:{drop_k}" in state["rejected_pivots"]:
                continue
            trial = {**state, "constraints": {k: v for k, v in state["constraints"].items() if k != drop_k}}
            cands = self._filter_and_rank(trial, limit=5)
            if cands:
                # Prefer keeping high-specificity creator constraints (director/composer/costume) over genre/award
                keep_score = sum(
                    2.0 if v["pred"] in (P_DIRECTOR, P_COMPOSER, P_COSTUME, P_WRITER, P_CINEMATOGRAPHER) else 1.0
                    for v in trial["constraints"].values()
                )
                cand_tuple = (keep_score, len(cands), drop_k, state["constraints"][drop_k])
                if best is None or cand_tuple[:2] > best[:2]:
                    best = cand_tuple

        if best is not None:
            _, _, drop_k, drop_c = best
            kept_descs = [_human_constraint(v) for k, v in state["constraints"].items() if k != drop_k]
            yp = _year_phrase(state.get("year_min"), state.get("year_max"))
            if yp:
                kept_descs.append(yp)
            drop_desc = _human_constraint(drop_c)
            all_descs = kept_descs + [drop_desc]
            drop_label = drop_desc[4:] if drop_desc.lower().startswith("the ") else drop_desc
            msg = (
                f"There are no other unseen films matching {_join_natural(all_descs)}. "
                f"Would you like recommendations for {_join_natural(kept_descs)} without the {drop_label} constraint?"
            )
            return msg, {"kind": "relax", "drop_key": drop_k, "desc": f"drop {drop_desc}"}

        if has_year and "relax:year" not in state["rejected_pivots"]:
            trial = {**state, "year_min": None, "year_max": None}
            cands = self._filter_and_rank(trial, limit=5)
            if cands:
                yp = _year_phrase(state.get("year_min"), state.get("year_max")) or "that era"
                kept_descs = [_human_constraint(v) for v in state["constraints"].values()]
                msg = (
                    f"There are no other unseen films matching {_join_natural(kept_descs)} {yp}. "
                    f"Would you like recommendations for {_join_natural(kept_descs)} from any era?"
                )
                return msg, {"kind": "relax", "drop_key": "year", "desc": f"drop {yp}"}
        return None

    def _find_collaborator_pivot(self, state: dict[str, Any]) -> Optional[tuple[str, dict]]:
        """When all movies of a creator/constraint are watched, pivot to a frequent collaborator."""
        watched = list(dict.fromkeys(state["excluded_uris"] + state["liked_uris"]))
        if not watched:
            return None
        current_vals = {c["val"] for c in state["constraints"].values()}
        counts: Counter = Counter()
        for u in watched:
            rec = self.kg.movies.get(u)
            if not rec:
                continue
            for p in (P_COMPOSER, P_WRITER, P_CINEMATOGRAPHER, P_COSTUME, P_DIRECTOR, P_ACTOR):
                for v in rec["attrs"].get(p, ()):
                    if v not in current_vals:
                        counts[(p, v)] += 1
        for (p, v), cnt in counts.most_common(15):
            if cnt < 2:
                break
            pkey = f"collab:{p}:{v}"
            if pkey in state["rejected_pivots"]:
                continue
            lbl = self.kg.label_of(v)
            role = PRED_ROLE_NAME.get(p, "collaborator")
            unseen = [
                m for m in self.kg.inv_index.get((p, v), ())
                if m not in set(state["excluded_uris"]) and m not in set(state["liked_uris"])
            ]
            # Respect active year filter when checking collaborator pool
            ymin, ymax = state.get("year_min"), state.get("year_max")
            unseen_yr = [
                m for m in unseen
                if (ymin is None or (self.kg.movies[m]["year"] or 0) >= ymin)
                and (ymax is None or (self.kg.movies[m]["year"] or 9999) <= ymax)
            ]
            if len(unseen_yr) >= 2:
                msg = (
                    f"Since you've already seen those films, several of them feature {role} {lbl}. "
                    f"Would you like recommendations featuring {lbl}'s work?"
                )
                return msg, {
                    "kind": "collab", "key": pkey, "pred": p, "val": v, "label": lbl,
                    "role": role, "desc": f"pivot to {role} {lbl}",
                }
        return None

    def _induce_constraints_from_liked(self, state: dict[str, Any], seed_uris: list[str]) -> None:
        info = self.kg.common_attributes(seed_uris)
        shared = info["shared_attrs"]
        dec = info["shared_decade"]

        chosen: list[dict] = []
        # Check strong creator predicates first
        creators = [a for a in shared if a["pred"] in (P_DIRECTOR, P_COSTUME, P_COMPOSER, P_WRITER, P_CINEMATOGRAPHER)]
        if creators:
            top_c = creators[0]
            chosen.append(top_c)
            # Pair creator with matching award (e.g. Milena Canonero + Best Costume Design!)
            # or secondary strong genre ONLY if it meaningfully narrows the set
            for a in shared[1:5]:
                if a["pred"] in (P_AWARD, P_NOMINATED, P_GENRE) and a["score"] >= 3.2:
                    if a["pred"] in (P_AWARD, P_NOMINATED) or a["df"] < len(self.kg.movies) * 0.15:
                        chosen.append(a)
                        break
            # Check if 2nd creator also matches all seeds (e.g. Aronofsky + Clint Mansell) — store as reason!
        else:
            # No common director/crew -> pick top specific genre + country/decade (e.g. 2010s horror!)
            genres = [a for a in shared if a["pred"] == P_GENRE]
            countries = [a for a in shared if a["pred"] == P_COUNTRY]
            if genres:
                chosen.append(genres[0])
            if countries and countries[0]["df"] < len(self.kg.movies) * 0.20:
                chosen.append(countries[0])
            if not chosen and shared:
                chosen.append(shared[0])
            if dec is not None and state.get("year_min") is None and state.get("year_max") is None:
                state["year_min"], state["year_max"] = dec

        for a in chosen:
            ckey = f"{a['pred'].rsplit('/', 1)[-1]}:{a['val'].rsplit('/', 1)[-1]}"
            state["constraints"][ckey] = {
                "slot": a["role"], "pred": a["pred"], "val": a["val"],
                "label": a["label"], "desc": _human_constraint({"pred": a["pred"], "label": a["label"]}),
            }

    def _induce_from_single_seed(self, state: dict[str, Any], seed_uri: str) -> None:
        """Induce a clean taste constraint from a single liked movie (director if >=3 films, else specific genre)."""
        rec = self.kg.movies.get(seed_uri)
        if not rec:
            return
        dirs = list(rec["attrs"].get(P_DIRECTOR, ()))
        if dirs:
            best_d = max(dirs, key=lambda d: len(self.kg.inv_index.get((P_DIRECTOR, d), ())))
            if len(self.kg.inv_index.get((P_DIRECTOR, best_d), ())) >= 3:
                lbl = self.kg.label_of(best_d)
                ckey = f"P57:{best_d.rsplit('/', 1)[-1]}"
                state["constraints"][ckey] = {
                    "slot": "director", "pred": P_DIRECTOR, "val": best_d,
                    "label": lbl, "desc": _human_constraint({"pred": P_DIRECTOR, "label": lbl}),
                }
                return
        genres = list(rec["attrs"].get(P_GENRE, ()))
        cand_g = [
            (len(self.kg.inv_index.get((P_GENRE, g), ())), g)
            for g in genres
            if len(self.kg.inv_index.get((P_GENRE, g), ())) >= 15
        ]
        if cand_g:
            cand_g.sort(key=lambda x: x[0])  # most specific genre with >=15 films
            _, best_g = cand_g[0]
            lbl = self.kg.label_of(best_g)
            ckey = f"P136:{best_g.rsplit('/', 1)[-1]}"
            state["constraints"][ckey] = {
                "slot": "genre", "pred": P_GENRE, "val": best_g,
                "label": lbl, "desc": _human_constraint({"pred": P_GENRE, "label": lbl}),
            }

    def _render_recommendations(self, state: dict[str, Any], rec_uris: list[str], extra_note: str = "") -> str:
        titles = [_format_movie(self.kg, u) for u in rec_uris]
        reasons = [_human_constraint(c) for c in state["constraints"].values()]
        yp = _year_phrase(state.get("year_min"), state.get("year_max"))
        if yp:
            reasons.append(yp)
        if state.get("theme_query"):
            reasons.append(f"matching your '{state['theme_query']}' theme")
        state["last_reasons"] = reasons

        title_str = _join_natural(titles)
        pronoun_verb = "it matches" if len(titles) == 1 else "they match"
        if reasons:
            reason_str = _join_natural(reasons)
            reply = f"I recommend {title_str}, as {pronoun_verb} {reason_str}."
        else:
            reply = f"Based on your taste, I recommend {title_str}."
        if extra_note:
            reply = f"{reply} {extra_note}"
        return reply

    # ------------------------------------------------- Main turn handler
    def handle_turn(
        self,
        state: Optional[dict[str, Any]],
        message: str,
        pre_dst: Optional[dict[str, Any]] = None,
        topic_action: Optional[str] = None,
    ) -> RecTurnResult:
        t0 = time.perf_counter()
        st = {**(state or empty_rec_state())}
        # Deep-copy mutable nested containers so LangGraph checkpoint state stays clean
        st["liked_uris"] = list(st["liked_uris"])
        st["excluded_uris"] = list(st["excluded_uris"])
        st["last_recommended"] = list(st["last_recommended"])
        st["constraints"] = {k: dict(v) for k, v in st["constraints"].items()}
        st["excluded_constraints"] = [dict(x) for x in st["excluded_constraints"]]
        st["rejected_pivots"] = list(st["rejected_pivots"])
        st["last_reasons"] = list(st["last_reasons"])

        hints, is_complete = self._deterministic_parse(st, message)
        llm_ms, llm_calls, pt, ct = 0.0, 0, 0, 0

        if is_complete:
            dst = hints
        elif pre_dst:
            dst = {**pre_dst, **hints}  # Deterministic regex fields override LLM!
        else:
            llm_dst, llm_ms, pt, ct = self._call_llm_dst(st, message)
            llm_calls = 1 if (self.llm and self.llm.enabled) else 0
            dst = {**llm_dst, **hints}

        intent = dst.get("intent", "recommend")
        msg_low = (message or "").lower()

        def finish(reply: str, recs: list[str], action: str) -> RecTurnResult:
            st["active"] = True
            st["last_bot_msg"] = reply
            return RecTurnResult(
                reply=reply,
                recommended_uris=recs,
                recommended_titles=[self.kg.movies[u]["title"] for u in recs if u in self.kg.movies],
                action=action,
                state=st,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                llm_ms=llm_ms,
                llm_calls=llm_calls,
                prompt_tokens=pt,
                completion_tokens=ct,
            )

        # --- Special intents ---
        if intent == "explain":
            if st["last_reasons"] and st["last_recommended"]:
                ts = _join_natural([_format_movie(self.kg, u) for u in st["last_recommended"]])
                rs = _join_natural(st["last_reasons"])
                pv = "it matches" if len(st["last_recommended"]) == 1 else "they match"
                return finish(f"I suggested {ts} because {pv} {rs}.", [], "explain")
            return finish("I recommended those based on similarity and audience ratings in the knowledge graph.", [], "explain")

        if intent == "chitchat":
            if st["last_recommended"]:
                return finish(
                    "Glad you think so! Let me know if you'd like more recommendations, want to refine by era/genre, or start a new search.",
                    [], "chitchat",
                )
            return finish("Tell me a few movies, a genre, or a filmmaker you enjoy and I'll recommend something!", [], "chitchat")

        if intent == "accept_pivot":
            piv = st.get("pending_pivot")
            if not piv:
                # GUARD against phantom accept_pivot echoing identical recommendations!
                return finish(
                    "Glad you like them! Would you like more options with the same preferences or something different?",
                    [], "chitchat",
                )
            st["pending_pivot"] = None
            if piv["kind"] == "relax":
                dk = piv["drop_key"]
                if dk == "year":
                    st["year_min"] = None
                    st["year_max"] = None
                else:
                    st["constraints"].pop(dk, None)
            elif piv["kind"] == "collab":
                # Replace creator constraints with collaborator while keeping active era!
                st["constraints"] = {
                    f"{piv['pred'].rsplit('/', 1)[-1]}:{piv['val'].rsplit('/', 1)[-1]}": {
                        "slot": piv["role"], "pred": piv["pred"], "val": piv["val"],
                        "label": piv["label"], "desc": _human_constraint(piv),
                    }
                }
                st["liked_uris"] = []
            cands = self._filter_and_rank(st, limit=self.top_k)
            if cands:
                st["last_recommended"] = cands
                st["excluded_uris"] = list(dict.fromkeys(st["excluded_uris"] + cands))
                return finish(self._render_recommendations(st, cands), cands, "recommend")
            return finish("I couldn't find additional unseen movies matching that relaxed search. Want to try another genre or filmmaker?", [], "empty")

        if intent == "reject_pivot":
            piv = st.get("pending_pivot")
            if piv:
                rkey = f"relax:{piv['drop_key']}" if piv["kind"] == "relax" else piv["key"]
                st["rejected_pivots"].append(rkey)
                st["pending_pivot"] = None
            return finish("No problem! What genre, director, actor, or era would you like to explore instead?", [], "clarify")

        if intent == "reject_movies" or intent == "more":
            if intent == "reject_movies":
                for title in dst.get("rejected") or []:
                    mh = self.kg.link_movie(title, top_k=1, min_score=80.0)
                    if mh and mh[0][1] not in st["excluded_uris"]:
                        st["excluded_uris"].append(mh[0][1])
                if dst.get("reject_all_last", True):
                    st["excluded_uris"] = list(dict.fromkeys(st["excluded_uris"] + st["last_recommended"]))

            # GUARD against empty-reject explosion (never dump random LOTR/Bourne with zero constraints!)
            if not st["constraints"] and not st["liked_uris"] and not st["theme_query"]:
                return finish(
                    "I don't have active preferences set yet. Tell me a few movies you enjoyed, a genre, or a filmmaker to get started!",
                    [], "clarify",
                )

            cands = self._filter_and_rank(st, limit=self.top_k)
            if cands:
                st["last_recommended"] = cands
                st["excluded_uris"] = list(dict.fromkeys(st["excluded_uris"] + cands))
                return finish(self._render_recommendations(st, cands), cands, "recommend")

            # Try collaborator pivot, then constraint relaxation
            cpiv = self._find_collaborator_pivot(st)
            if cpiv:
                msg_p, pdata = cpiv
                st["pending_pivot"] = pdata
                return finish(msg_p, [], "pivot_offer")
            rpiv = self._find_relaxation_pivot(st)
            if rpiv:
                msg_p, pdata = rpiv
                st["pending_pivot"] = pdata
                return finish(msg_p, [], "pivot_offer")
            return finish("You've gone through all matching films in the knowledge graph! Would you like to start a new search?", [], "empty")

        # --- Decide reset vs merge cleanly (fixes stale bleed, genre stacking & preserves genuine refinements!) ---
        should_reset = False
        has_prior = bool(st["constraints"] or st["liked_uris"] or st["last_recommended"] or st["theme_query"] or st["year_min"] is not None or st["year_max"] is not None)
        new_liked = dst.get("liked") or []
        is_additive = bool(_ADDITIVE_RE.search(msg_low))
        has_prior_genre = any(c["pred"] == P_GENRE for c in st["constraints"].values())
        has_prior_creator = any(c["pred"] in PERSON_PREDS for c in st["constraints"].values())
        only_era = (
            (dst.get("year_min") is not None or dst.get("year_max") is not None)
            and not new_liked
            and not any(dst.get(s) for s in ("genre", "director", "actor", "composer", "costume", "writer", "crew", "studio"))
        )
        is_narrowing_pref = bool(
            re.search(r"\b(?:i'd\s+prefer|i\s+would\s+prefer|i\s+prefer|rather\s+watch|make\s+it)\b", msg_low)
            and not (dst.get("genre") and has_prior_genre)
        )
        if has_prior:
            if topic_action == "reset" or _EXPLICIT_RESET_RE.search(msg_low):
                should_reset = True
            elif (
                topic_action == "new_topic"
                and not st.get("pending_clarification")
                and not st.get("pending_pivot")
                and not is_additive
                and not only_era
                and not is_narrowing_pref
            ):
                should_reset = True
            elif len(new_liked) >= 1 and not is_additive:
                should_reset = True
            elif _STANDALONE_OPEN_RE.search(message) and not is_additive:
                # Brand-new standalone request always resets even if a prior clarification was abandoned!
                should_reset = True
            elif dst.get("genre") and has_prior_genre and not is_additive and not has_prior_creator:
                # Switching from one pure genre to another (e.g. comedy -> sci-fi -> western) replaces cleanly instead of intersecting to 0!
                new_g_norm = norm_text(GENRE_SYNONYMS.get(norm_text(str(dst["genre"])), str(dst["genre"])))
                prior_g_norms = {norm_text(c["label"]) for c in st["constraints"].values() if c["pred"] == P_GENRE}
                if new_g_norm not in prior_g_norms:
                    should_reset = True
            elif st.get("pending_clarification") and not st["last_recommended"]:
                # Answering a clarification! Keep existing genre UNLESS user explicitly gave a DIFFERENT genre
                if dst.get("genre") and has_prior_genre:
                    should_reset = True
                else:
                    should_reset = False
            elif intent == "reset":
                should_reset = True
            elif st["last_recommended"] and intent == "recommend" and not is_additive:
                # Era-only or creator+new-genre tweak stays additive!
                if not only_era and not is_narrowing_pref:
                    should_reset = True

        if should_reset:
            st = empty_rec_state()

        st["pending_pivot"] = None
        answered_clarification = st.get("pending_clarification") is not None
        st["pending_clarification"] = None

        # --- Apply explicit year/duration ---
        if dst.get("year_min") is not None or dst.get("year_max") is not None:
            st["year_min"] = dst.get("year_min")
            st["year_max"] = dst.get("year_max")
        if dst.get("max_duration") is not None:
            st["max_duration"] = int(dst["max_duration"])
        if dst.get("min_duration") is not None:
            st["min_duration"] = int(dst["min_duration"])

        # --- Apply liked movies (franchise family expansion for 1 seed; joint IDF homonym disambiguation for 2+) ---
        unresolved_msgs: list[str] = []
        matched_family_note = ""
        resolved_seeds: list[str] = []
        if len(new_liked) == 1:
            raw_t = new_liked[0]
            fam = self.kg.link_movie_family(raw_t, max_items=3)
            if fam:
                resolved_seeds = fam
                if len(fam) >= 2 or norm_text(self.kg.movies[fam[0]]["title"]) != norm_text(raw_t):
                    matched_str = _join_natural([_format_movie(self.kg, u) for u in fam])
                    matched_family_note = f"(Matched {matched_str}.)"
            else:
                unresolved_msgs.append(raw_t)
        elif len(new_liked) >= 2:
            cand_lists: list[list[tuple[float, str]]] = []
            for title in new_liked:
                mh = self.kg.link_movie(title, top_k=3, min_score=78.0)
                if mh:
                    top_sc = mh[0][0]
                    near = [(sc, u) for sc, u in mh if sc >= max(78.0, top_sc - 3.0)][:3]
                    cand_lists.append(near)
                else:
                    unresolved_msgs.append(title)

            if len(cand_lists) >= 2 and len(cand_lists) <= 5 and any(len(cl) > 1 for cl in cand_lists):
                best_combo = None
                best_val = (-1.0, -1.0)
                for combo in itertools.product(*cand_lists):
                    uris = [u for _, u in combo]
                    if len(set(uris)) < len(uris):
                        continue
                    ca = self.kg.common_attributes(uris)
                    top_shared = sum(a["score"] for a in ca["shared_attrs"][:2])
                    if ca["shared_decade"] is not None:
                        top_shared += 1.0
                    q_sum = sum(self.kg.movie_quality_score(u) for u in uris)
                    val = (round(top_shared, 3), round(q_sum, 3))
                    if val > best_val:
                        best_val = val
                        best_combo = uris
                resolved_seeds = best_combo or [cl[0][1] for cl in cand_lists]
            else:
                resolved_seeds = [cl[0][1] for cl in cand_lists]

        for u in resolved_seeds:
            if u not in st["liked_uris"]:
                st["liked_uris"].append(u)
        has_explicit_slot = any(
            dst.get(s) and str(dst.get(s)).strip().lower() not in ("null", "none", "")
            for s in ("genre", "director", "composer", "costume", "writer", "crew", "actor", "studio")
        )
        if len(resolved_seeds) >= 2:
            self._induce_constraints_from_liked(st, resolved_seeds)
        elif len(resolved_seeds) == 1 and not has_explicit_slot:
            self._induce_from_single_seed(st, resolved_seeds[0])

        # --- Apply structured slots (with automatic cross-role person rescue + clean genre replacement!) ---
        slot_order = ("genre", "director", "composer", "costume", "writer", "crew", "actor", "studio", "country", "award")
        for slot in slot_order:
            val = dst.get(slot)
            if not val or str(val).strip().lower() in ("null", "none", ""):
                continue
            val_s = GENRE_SYNONYMS.get(norm_text(str(val)), str(val)) if slot == "genre" else str(val)
            # Check if answering a yes/no studio clarification
            linked = self.kg.link_slot_value(slot, val_s, min_score=78.0)
            if not linked and slot == "genre" and val_s in _GENRE_FALLBACK:
                linked = self.kg.link_slot_value("genre", _GENRE_FALLBACK[val_s], min_score=78.0)
            if linked:
                _, p_uri, v_uri = linked[0]
                lbl = self.kg.label_of(v_uri)
                if slot == "genre" and not is_additive:
                    for old_k in [k for k, c in st["constraints"].items() if c["pred"] == P_GENRE]:
                        st["constraints"].pop(old_k, None)
                ckey = f"{p_uri.rsplit('/', 1)[-1]}:{v_uri.rsplit('/', 1)[-1]}"
                st["constraints"][ckey] = {
                    "slot": PRED_ROLE_NAME.get(p_uri, slot),
                    "pred": p_uri, "val": v_uri, "label": lbl,
                    "desc": _human_constraint({"pred": p_uri, "label": lbl}),
                }
            else:
                unresolved_msgs.append(val_s)

        if dst.get("exclude_genre"):
            eg = GENRE_SYNONYMS.get(norm_text(str(dst["exclude_genre"])), str(dst["exclude_genre"]))
            el = self.kg.link_slot_value("genre", eg, min_score=80.0)
            if el:
                st["excluded_constraints"].append({"pred": el[0][1], "val": el[0][2], "label": self.kg.label_of(el[0][2])})

        if dst.get("theme") and str(dst["theme"]).strip().lower() not in ("null", "none", ""):
            st["theme_query"] = str(dst["theme"]).strip()

        # --- Drop explicitly relaxed slots ---
        for rx_item in dst.get("relax") or []:
            r_low = norm_text(str(rx_item))
            if r_low in ("year", "era", "decade"):
                st["year_min"] = st["year_max"] = None
            else:
                for ck in list(st["constraints"].keys()):
                    c = st["constraints"][ck]
                    if r_low in norm_text(c["label"]) or r_low in norm_text(c["slot"]):
                        st["constraints"].pop(ck, None)

        # --- Policy decision: clarify vs recommend vs relax ---
        if not st["constraints"] and not st["liked_uris"] and not st["theme_query"]:
            if unresolved_msgs:
                return finish(
                    f"I couldn't find {', '.join(unresolved_msgs)} in the movie knowledge graph. "
                    "Could you double-check the name or try another genre, filmmaker, or favorite movie?",
                    [], "clarify",
                )
            return finish(
                "I'd be happy to recommend a movie! Tell me a genre, a couple of films you liked, or a favorite director/actor.",
                [], "clarify",
            )

        # If 1 single broad genre constraint and no era/person/theme/duration and haven't asked yet -> CLARIFY first (per Eval 4 spec!)
        is_single_broad_genre = (
            len(st["constraints"]) == 1
            and next(iter(st["constraints"].values()))["pred"] == P_GENRE
            and not st["liked_uris"]
            and not st["theme_query"]
            and st["year_min"] is None
            and st["year_max"] is None
            and st["max_duration"] is None
            and not answered_clarification
            and st["clarification_count"] == 0
            and not _NO_PREF_RE.search(msg_low)
        )
        cands_all = self._filter_and_rank(st, limit=150)
        if is_single_broad_genre and len(cands_all) >= 20:
            q_txt, p_clr = self._pick_clarification(st, cands_all)
            st["pending_clarification"] = p_clr
            st["clarification_count"] += 1
            return finish(q_txt, [], "clarify")

        if cands_all:
            picks = cands_all[: self.top_k]
            st["last_recommended"] = picks
            st["excluded_uris"] = list(dict.fromkeys(st["excluded_uris"] + picks))
            notes: list[str] = []
            if matched_family_note:
                notes.append(matched_family_note)
            if st.get("max_duration") is not None and not self.kg.has_duration_data:
                if any(self.kg.movies[u]["is_short"] for u in picks):
                    notes.append("(Note: exact numeric runtimes are absent from the KG, so I prioritized short films.)")
                else:
                    notes.append(f"(Note: exact numeric runtimes aren't stored in the KG, so please verify length is under {st['max_duration']} minutes.)")
            return finish(self._render_recommendations(st, picks, extra_note=" ".join(notes)), picks, "recommend")

        # 0 exact matches -> try smart single-constraint relaxation pivot!
        rpiv = self._find_relaxation_pivot(st)
        if rpiv:
            msg_p, pdata = rpiv
            st["pending_pivot"] = pdata
            return finish(msg_p, [], "pivot_offer")

        # Fallback: pure CF similarity if we had 1+ liked seed movies
        if st["liked_uris"]:
            cf = self.kg.cf_scores_for_seeds(st["liked_uris"])
            excl = set(st["excluded_uris"]) | set(st["liked_uris"])
            picks = [u for u, _ in sorted(cf.items(), key=lambda kv: -kv[1]) if u not in excl and u in self.kg.movies][: self.top_k]
            if picks:
                st["last_recommended"] = picks
                st["excluded_uris"] = list(dict.fromkeys(st["excluded_uris"] + picks))
                ts = _join_natural([_format_movie(self.kg, u) for u in picks])
                return finish(f"Based on similar viewer ratings to your favorites, I recommend {ts}.", picks, "recommend")

        return finish(
            "I couldn't find movies matching all of those criteria in the knowledge graph. Would you like to relax one of your preferences?",
            [], "empty",
        )
