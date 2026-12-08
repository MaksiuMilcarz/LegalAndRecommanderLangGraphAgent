import json
import random
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from rapidfuzz import fuzz

try:
    from .kg_index import (
        MovieKGIndex,
        P_ACTOR,
        P_AWARD,
        P_CINEMATOGRAPHER,
        P_COMPOSER,
        P_COSTUME,
        P_DIRECTOR,
        P_EDITOR,
        P_NOMINATED,
        P_PROD_DESIGNER,
        P_PRODUCER,
        P_WRITER,
        SHORT_MINUTES_THRESHOLD,
        norm,
    )
except ImportError:
    from kg_index import (
        MovieKGIndex,
        P_ACTOR,
        P_AWARD,
        P_CINEMATOGRAPHER,
        P_COMPOSER,
        P_COSTUME,
        P_DIRECTOR,
        P_EDITOR,
        P_NOMINATED,
        P_PROD_DESIGNER,
        P_PRODUCER,
        P_WRITER,
        SHORT_MINUTES_THRESHOLD,
        norm,
    )

PERSON_PREDS = {
    P_DIRECTOR,
    P_ACTOR,
    P_WRITER,
    P_COMPOSER,
    P_COSTUME,
    P_CINEMATOGRAPHER,
    P_PRODUCER,
    P_EDITOR,
    P_PROD_DESIGNER,
}

THANKS_RE = re.compile(
    r"^\s*(?:ok(?:ay)?[\s,!]*)?(?:great|awesome|cool|perfect|nice|alright)?[\s,!]*"
    r"(?:thanks?(?:\s+a\s+lot|\s+so\s+much|\s+very\s+much|\s+for\s+the\s+help|\s+for\s+your\s+help)?|"
    r"thank\s+you(?:\s+so\s+much|\s+very\s+much|\s+for\s+the\s+help)?|thx|cheers|bye|goodbye|"
    r"see\s+ya|have\s+a\s+(?:good|nice)\s+(?:day|one|evening))"
    r"[\s!.?]*$",
    re.IGNORECASE,
)
GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening))[\s!.?]*$",
    re.IGNORECASE,
)
WHY_RE = re.compile(
    r"\b(?:why\s+did\s+you\s+(?:recommend|suggest)|why\s+(?:those|these|that\s+one)|what\s+makes\b.+\b(?:good\s+match|similar))\b",
    re.IGNORECASE,
)
NO_PREF_RE = re.compile(
    r"\b(either|don't\s+care|do\s+not\s+care|don't\s+mind|do\s+not\s+mind|doesn't\s+matter|"
    r"does\s+not\s+matter|no\s+preference|anything|any\s+is\s+fine|surprise\s+me|up\s+to\s+you)\b",
    re.IGNORECASE,
)
ORDINAL_RE = re.compile(
    r"\bthe\s+(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|last)\s+(?:one|movie|film|suggestion)\b",
    re.IGNORECASE,
)
ORDINAL_MAP = {
    "first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2,
    "fourth": 3, "4th": 3, "fifth": 4, "5th": 4, "last": -1,
}

# Deterministic date / decade / duration helpers (merged with LLM DST)
DECADE4_RE = re.compile(r"\b(18\d0|19\d0|20\d0)s\b", re.IGNORECASE)
DECADE2_RE = re.compile(r"(?<!\d)'?(\d)0'?s\b", re.IGNORECASE)
BETWEEN_RE = re.compile(r"\bbetween\s+(\d{4})\s+and\s+(\d{4})\b", re.IGNORECASE)
AFTER_YEAR_RE = re.compile(r"\b(?:after|since|from)\s+(\d{4})\b(?:\s*(?:on|onward|or\s+later))?", re.IGNORECASE)
BEFORE_YEAR_RE = re.compile(r"\b(?:before|until|prior\s+to|earlier\s+than)\s+(\d{4})\b", re.IGNORECASE)
ERA_WORD_RE = re.compile(
    r"\d|\b(decades?|century|centuries|years?|newer|older|recent|modern|classic|vintage|"
    r"nineties|eighties|seventies|sixties|fifties|forties|thirties|twenties)\b",
    re.IGNORECASE,
)
SPOKEN_DURATIONS = [
    (r"\b(?:an|one)\s+hour\s+and\s+a\s+half\b|\b(?:one\s+and\s+a\s+half|1\.5)\s+hours?\b", "90 minutes"),
    (r"\bhalf\s+an\s+hour\b", "30 minutes"),
    (r"\b(?:an|one)\s+hour\b", "60 minutes"),
    (r"\btwo\s+hours\b", "120 minutes"),
    (r"\bthree\s+hours\b", "180 minutes"),
]
RUNTIME_MAX_RE = re.compile(
    r"(?:max(?:imum)?|at\s+most|under|less\s+than|no\s+(?:more|longer)\s+than|shorter\s+than|up\s+to|below|within)"
    r"\s*(\d{1,3}(?:\.\d)?)\s*(min|mins|minutes|hours?|hrs?|h)\b",
    re.IGNORECASE,
)
RUNTIME_MIN_RE = re.compile(
    r"(?:at\s+least|more\s+than|longer\s+than|over|min(?:imum)?)"
    r"\s*(\d{1,3}(?:\.\d)?)\s*(min|mins|minutes|hours?|hrs?|h)\b",
    re.IGNORECASE,
)
SHORT_WISH_RE = re.compile(r"\b(short|quick|not\s+too\s+long)\b", re.IGNORECASE)

SEEN_ALL_RE = re.compile(
    r"\b(?:already\s+)?(?:watched|seen|saw)\b[^.?!]{0,25}\b(?:all|them\s+all|all\s+of\s+them|every\s+one|both)\b",
    re.IGNORECASE,
)
RELAX_YEAR_RE = re.compile(
    r"\b(?:drop|remove|skip|relax|ignore|without|no\s+need\s+for|forget|doesn't\s+need|does\s+not\s+need|don't\s+need|do\s+not\s+need)\b"
    r"[^.?!]{0,35}\b(?:\d{4}s?|year|years|decade|era|century)\b"
    r"|\b(?:\d{4}s?|year|years|decade|era|century)\b[^.?!]{0,25}\b(?:doesn't|does\s+not|don't|do\s+not)\s+(?:matter|need)\b",
    re.IGNORECASE,
)
NEG_PREFIX_RE = re.compile(
    r"(?:\bno|\bnot|\bwithout|\bexcept|\bavoid|\bnever|\bdon't\s+(?:want|like))\s+(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)
RULE_GENRES = (
    "romantic comedy", "science fiction", "sci-fi", "scifi", "sci fi", "film noir",
    "animated", "animation", "cartoon", "cartoons", "anime",
    "horror", "drama", "comedy", "thriller", "action", "adventure",
    "fantasy", "romance", "crime", "mystery", "western", "musical",
    "documentary", "biopic", "romcom", "rom com",
)
RULE_STUDIOS = ("Disney", "Pixar", "Studio Ghibli", "Ghibli", "DreamWorks", "Warner Bros")

DST_SYSTEM_PROMPT = """Extract the user's intent and ONLY the new/updated fields explicitly mentioned in their LATEST message as compact JSON.
NEVER copy old constraints from the bot message if the user did not mention them in their latest message.
Omit any field that is null or empty.

Intents:
- "recommend": asking for movie recommendations (with preferences or liked movies).
- "refine": answering a clarification question, narrowing down, or adding/removing a constraint on the current search.
- "reset": explicitly starting a new, unrelated movie search (e.g., "Actually, forget that. Recommend a cartoon", "What about some romantic comedies?").
- "more": asking for more/different movies with the SAME preferences (e.g., "anything else?", "something different?").
- "accept_pivot": agreeing to the bot's pending proposal (e.g., "yes", "yes, she is good!", "that is ok, even if he didn't win an award").
- "reject_pivot": declining the bot's pending proposal (e.g., "no", "no, I don't like her").
- "reject_movies": already watched or disliked recommended movies.
- "factual": direct factual question about a movie/person (e.g., "Who directed Inception?"), NOT asking for recommendations.
- "chitchat": polite thanks, goodbye, greeting, or brief social remark with no movie request.

Allowed keys:
- "intent": string (required)
- "liked": list of liked movie titles
- "rejected": list of disliked/watched movie titles
- "reject_all_last": true (if user watched/disliked all last recommended movies or asks for something different)
- "genre", "director", "actor", "crew", "studio", "country", "award": string (use "crew" for composer/scored by, costume designer, writer, cinematographer, producer)
- "theme": short phrase for plot, mood, setting, or topic (e.g., "Christmas", "time travel", "cozy friendship")
- "exclude_genre", "exclude_actor", "exclude_director", "exclude_country", "exclude_studio": string (ONLY if user explicitly says they do NOT want it)
- "year_min", "year_max": int ("1950s" -> 1950..1959; "90s" -> 1990..1999; "2000s" -> 2000..2009; "after 2000" -> year_min: 2000; "before 2000" -> year_max: 1999)
- "min_duration", "max_duration": int in minutes
- "relax": list of constraint names or entity names to drop (e.g., ["award"], ["Helena Bonham Carter"], ["year"])

Examples:
User: I enjoyed The Grand Budapest Hotel, Marie Antoinette, and Barry Lyndon. Can you recommend some movies?
JSON: {"intent": "recommend", "liked": ["The Grand Budapest Hotel", "Marie Antoinette", "Barry Lyndon"]}
User: I watched Star Wars and Ghandi and I really liked them, what other similar movies could I watch?
JSON: {"intent": "recommend", "liked": ["Star Wars", "Ghandi"]}
User: I like movies scored by Gustavo Santaolalla from the 2000s, can you recommend me something to watch?
JSON: {"intent": "recommend", "crew": "Gustavo Santaolalla", "year_min": 2000, "year_max": 2009}
User: I like movies directed by Douglas Sirk from the 1950s, can you recommend me something to watch?
JSON: {"intent": "recommend", "director": "Douglas Sirk", "year_min": 1950, "year_max": 1959}
User: Recommend me a drama movie
JSON: {"intent": "recommend", "genre": "drama"}
User: I like 90s movies actually
JSON: {"intent": "refine", "year_min": 1990, "year_max": 1999}
User: Actually, I'd prefer something starring Clint Eastwood.
JSON: {"intent": "refine", "actor": "Clint Eastwood"}
User: I do not mind, but I want something short, maximum 75 min length
JSON: {"intent": "refine", "max_duration": 75}
User: What about some romantic comedies, or good Christmas movies?
JSON: {"intent": "reset", "genre": "romantic comedy", "theme": "Christmas"}
User: Something cozy about friendship from the 2000s, no horror
JSON: {"intent": "recommend", "theme": "cozy friendship", "year_min": 2000, "year_max": 2009, "exclude_genre": "horror"}
User: I already watched all of them
JSON: {"intent": "reject_movies", "reject_all_last": true}
User: I didn't like Pulp Fiction, could you recommend me something different?
JSON: {"intent": "reject_movies", "rejected": ["Pulp Fiction"], "reject_all_last": true}
User: yes, she is good!
JSON: {"intent": "accept_pivot"}
User: no
JSON: {"intent": "reject_pivot"}
User: that is ok, I think I would like the movies he worked on even if he didn't win an award
JSON: {"intent": "accept_pivot", "relax": ["award"]}
User: thanks for the help
JSON: {"intent": "chitchat"}
User: give me one with rayan gosling
JSON: {"intent": "refine", "actor": "Ryan Gosling"}
"""

NLG_SYSTEM_PROMPT = """You are a friendly, concise movie recommendation assistant.
Turn the provided JSON into 1-2 natural, conversational sentences.
STRICT RULES:
- The movies under "new_recommendations" are NEW films the user has NOT watched yet. NEVER write "If you enjoyed <recommended movie>" or "If you loved <recommended movie>" — always recommend them (e.g., "You might enjoy...", "I recommend...").
- Include EVERY movie title and year from "new_recommendations" verbatim. Never invent, alter, or add any other movie titles or years.
- Explain why briefly using ONLY "why_they_match" (and "note" if provided).
- Plain text only: no bullet lists, no markdown headers, no asterisks. Keep it brief, warm, and direct."""


@dataclass
class DialogueState:
    active: bool = False
    history: list[tuple[str, str]] = field(default_factory=list)
    liked_movies: list[str] = field(default_factory=list)
    excluded_movies: set[str] = field(default_factory=set)
    last_recommended: list[str] = field(default_factory=list)
    attr_constraints: dict[str, dict] = field(default_factory=dict)
    excluded_attr_constraints: dict[str, dict] = field(default_factory=dict)
    theme_query: Optional[str] = None
    year_min: Optional[int] = None
    year_max: Optional[int] = None
    max_duration: Optional[float] = None
    min_duration: Optional[float] = None
    clarification_count: int = 0
    pending_clarification: Optional[dict] = None
    pending_pivot: Optional[dict] = None
    waived_slots: set[str] = field(default_factory=set)
    rejected_pivots: set[str] = field(default_factory=set)

    def reset(self):
        self.liked_movies.clear()
        self.excluded_movies.clear()
        self.last_recommended.clear()
        self.attr_constraints.clear()
        self.excluded_attr_constraints.clear()
        self.theme_query = None
        self.year_min = None
        self.year_max = None
        self.max_duration = None
        self.min_duration = None
        self.clarification_count = 0
        self.pending_clarification = None
        self.pending_pivot = None
        self.waived_slots.clear()
        self.rejected_pivots.clear()

    def active_slot_names(self) -> set[str]:
        names = set()
        for k, v in self.attr_constraints.items():
            names.add(k)
            role = v["desc"].split(":", 1)[0].strip().lower()
            if role in ("actor", "cast member"):
                names.add("actor")
            elif role == "director":
                names.add("director")
            elif role == "genre":
                names.add("genre")
            elif role in ("studio", "production studio"):
                names.add("studio")
        if self.year_min is not None or self.year_max is not None:
            names.add("year")
        if self.max_duration is not None or self.min_duration is not None:
            names.add("duration")
        if self.theme_query:
            names.add("theme")
        return names

    def summary_for_llm(self, kg: MovieKGIndex) -> str:
        parts = []
        if self.liked_movies:
            parts.append("Liked movies: " + ", ".join(kg.label_of(u) for u in self.liked_movies))
        if self.attr_constraints:
            parts.append("Constraints: " + ", ".join(v["desc"] for v in self.attr_constraints.values()))
        if self.excluded_attr_constraints:
            parts.append("Excluded: " + ", ".join(v["desc"] for v in self.excluded_attr_constraints.values()))
        if self.theme_query:
            parts.append(f"Theme: {self.theme_query}")
        if self.year_min or self.year_max:
            parts.append(f"Years: {self.year_min or '...'} to {self.year_max or '...'}")
        if self.max_duration:
            parts.append(f"Max duration: {int(self.max_duration)} min")
        if self.min_duration:
            parts.append(f"Min duration: {int(self.min_duration)} min")
        if self.last_recommended:
            parts.append("Last recommended: " + ", ".join(kg.label_of(u) for u in self.last_recommended))
        if self.pending_pivot:
            parts.append(f"Pending bot proposal: {self.pending_pivot.get('desc')}")
        return " | ".join(parts) if parts else "None"


class MovieRecommender:
    def __init__(
        self,
        kg: MovieKGIndex,
        llm_chat: Callable[[str, str, int], str],
        use_llm_nlg: bool = True,
    ):
        self.kg = kg
        self.llm_chat = llm_chat
        self.use_llm_nlg = use_llm_nlg
        self.sessions: dict[str, DialogueState] = {}

    def get_state(self, room_id: str) -> DialogueState:
        if room_id not in self.sessions:
            self.sessions[room_id] = DialogueState()
        return self.sessions[room_id]

    def is_active(self, room_id: str) -> bool:
        return room_id in self.sessions and self.sessions[room_id].active

    def reset_room(self, room_id: str):
        if room_id in self.sessions:
            self.sessions[room_id].reset()
            self.sessions[room_id].active = False

    def resolve_reference(self, room_id: str, message: str) -> str:
        """Resolve ordinal references like 'Who directed the first one?' using last_recommended."""
        state = self.sessions.get(room_id)
        if not state or not state.last_recommended:
            return message
        m = ORDINAL_RE.search(message or "")
        if not m:
            return message
        idx = ORDINAL_MAP[m.group(1).lower()]
        if idx >= len(state.last_recommended):
            return message
        title = self.kg.label_of(state.last_recommended[idx])
        return message[: m.start()] + f"'{title}'" + message[m.end() :]

    def has_dialogue_evidence(self, room_id: str, message: str) -> bool:
        """Used by main.py/guardrails.py so short in-dialogue turns aren't falsely flagged out_of_scope."""
        state = self.sessions.get(room_id)
        if not state or not state.active:
            return False
        low = (message or "").strip().lower()
        if not low:
            return False
        if THANKS_RE.match(low) or GREETING_RE.match(low) or WHY_RE.search(low) or NO_PREF_RE.search(low):
            return True
        if DECADE4_RE.search(low) or DECADE2_RE.search(low) or AFTER_YEAR_RE.search(low) or BEFORE_YEAR_RE.search(low):
            return True
        if RUNTIME_MAX_RE.search(low) or RUNTIME_MIN_RE.search(low) or SHORT_WISH_RE.search(low) or SEEN_ALL_RE.search(low):
            return True
        if re.match(r"^\s*(?:yes|yeah|yep|sure|ok|okay|no|nope|nah|newer|older|recent|modern|classic)\b", low):
            return True
        if re.search(
            r"\b(movies?|films?|watch\w*|seen|recommend\w*|suggest\w*|genre|actor|actress|director|composer|"
            r"drama|comedy|horror|western|action|sci-?fi|cartoon|animat\w*|relax|constraint|something different|give me one)\b",
            low,
        ):
            return True
        return False

    # ------------------------------------------------------------ Main Entry
    def handle_message(
        self,
        room_id: str,
        message: str,
        qa_fallback: Optional[Callable[[str], str]] = None,
    ) -> str:
        state = self.get_state(room_id)
        msg_clean = (message or "").strip()

        if THANKS_RE.match(msg_clean):
            reply = "You're welcome! Let me know anytime if you'd like more movie recommendations."
            state.reset()
            state.active = False
            self._record_history(state, message, reply)
            return reply

        if GREETING_RE.match(msg_clean):
            reply = (
                "Hi! Tell me a few movies you've enjoyed, or share a genre, actor, director, "
                "era, or mood, and I'll find something great for you to watch."
            )
            self._record_history(state, message, reply)
            return reply

        if state.last_recommended and WHY_RE.search(msg_clean):
            reply = self._explain_last(state)
            self._record_history(state, message, reply)
            return reply

        dst = self._extract_dst(state, message)
        dst = self._merge_rule_hints(dst, state, message)
        print(f"[DST] room={room_id} -> {dst}", flush=True)
        intent = dst.get("intent", "recommend")

        if intent == "chitchat":
            reply = self._reply_chitchat(message)
            self._record_history(state, message, reply)
            return reply

        if intent == "factual" and qa_fallback is not None:
            resolved_q = self.resolve_reference(room_id, message)
            ans = qa_fallback(resolved_q)
            self._record_history(state, message, ans)
            return ans

        if self._should_reset(state, dst, message):
            state.reset()
            intent = "recommend"
        elif intent == "reset":
            # Overrode a premature reset during clarification -> treat as refinement
            intent = "refine"

        state.active = True
        just_added_keys = self._update_state(state, dst, intent, message)
        action = self._run_policy(state, intent, just_added_keys, message)
        reply = self._render_reply(action)

        self._record_history(state, message, reply)
        return reply

    @staticmethod
    def _record_history(state: DialogueState, user_msg: str, bot_msg: str):
        state.history.append(("user", user_msg))
        state.history.append(("bot", bot_msg))
        state.history = state.history[-8:]

    def _explain_last(self, state: DialogueState) -> str:
        titles = [self.kg.label_of(u) for u in state.last_recommended]
        reasons = self._build_reasons(state)
        if reasons:
            return f"I recommended {self._join_list(titles)} because they match your preference for {self._join_list(reasons)}."
        return f"I recommended {self._join_list(titles)} as top-rated matches for your request."

    # ------------------------------------------------------------ Deterministic Rule Merger
    def _merge_rule_hints(self, dst: dict, state: DialogueState, message: str) -> dict:
        """Deterministically parse decades, durations, seen-all, genres, and studios so 2B/4B never drop them."""
        out = dict(dst)
        low = (message or "").lower()

        # 0. Force reject_movies on "already seen/watched all of them" so "can you recommend..." never wipes state
        if state.last_recommended and SEEN_ALL_RE.search(low):
            has_new_target = any(out.get(k) for k in ("liked", "liked_movies", "genre", "director", "actor", "crew"))
            if not has_new_target:
                out["intent"] = "reject_movies"
                out["reject_all_last"] = True

        # 1. Strip hallucinated LLM years when user mentioned no digits or era words
        if not ERA_WORD_RE.search(low):
            out.pop("year_min", None)
            out.pop("year_max", None)

        # 2. Explicit deterministic year / multi-decade extraction (overrides partial LLM bounds)
        m_between = BETWEEN_RE.search(low)
        dec4_hits = [int(d) for d in DECADE4_RE.findall(low)]
        dec2_hits = [int(d) for d in DECADE2_RE.findall(low)]
        if m_between:
            a, b = sorted((int(m_between.group(1)), int(m_between.group(2))))
            out["year_min"], out["year_max"] = a, b
        elif dec4_hits:
            out["year_min"], out["year_max"] = min(dec4_hits), max(dec4_hits) + 9
        elif dec2_hits:
            starts = [2000 + d * 10 if d <= 2 else 1900 + d * 10 for d in dec2_hits]
            out["year_min"], out["year_max"] = min(starts), max(starts) + 9
        else:
            m_after = AFTER_YEAR_RE.search(low)
            m_before = BEFORE_YEAR_RE.search(low)
            if m_after:
                out["year_min"] = int(m_after.group(1))
                if "after" in m_after.group(0) or "since" in m_after.group(0) or "later" in m_after.group(0):
                    out.pop("year_max", None)
            if m_before:
                yr = int(m_before.group(1))
                out["year_max"] = yr - 1 if "before" in m_before.group(0) else yr
                if not m_after:
                    out.pop("year_min", None)
            if not m_after and not m_before:
                split = (state.pending_clarification or {}).get("split", 2000)
                if re.search(r"\bthis\s+century\b", low):
                    out["year_min"] = 2000
                    out.pop("year_max", None)
                elif re.search(r"\b(recent|latest)\b", low) and out.get("year_min") is None:
                    out["year_min"] = 2018
                elif re.search(r"\b(newer|modern|contemporary)\b", low) and out.get("year_min") is None:
                    out["year_min"] = split
                elif re.search(r"\b(older|classics?|vintage|old\s+ones)\b", low) and out.get("year_max") is None:
                    out["year_max"] = split - 1

        # 3. Deterministic runtime extraction
        dur_low = low
        for pat, rep in SPOKEN_DURATIONS:
            dur_low = re.sub(pat, rep, dur_low)
        m_rmax = RUNTIME_MAX_RE.search(dur_low)
        if m_rmax:
            val = float(m_rmax.group(1)) * (60.0 if m_rmax.group(2).startswith("h") else 1.0)
            out["max_duration"] = int(round(val))
        elif SHORT_WISH_RE.search(dur_low) and out.get("max_duration") is None:
            if re.search(r"\b(movie|film|something|one|cartoon|length|runtime|evening)\b", dur_low):
                out["max_duration"] = 75
        m_rmin = RUNTIME_MIN_RE.search(dur_low)
        if m_rmin:
            val = float(m_rmin.group(1)) * (60.0 if m_rmin.group(2).startswith("h") else 1.0)
            out["min_duration"] = int(round(val))

        # 4. Promote genre words misrouted into "theme" (e.g. "cartoon", "animated") & rescue dropped genres/studios
        if out.get("intent") not in ("factual", "chitchat", "accept_pivot", "reject_pivot"):
            theme_str = str(out.get("theme") or "").strip().lower()
            if theme_str and any(theme_str in (g, g + "s") for g in RULE_GENRES):
                if not out.get("genre"):
                    out["genre"] = theme_str
                out.pop("theme", None)

            if not out.get("genre") and not (out.get("liked") or out.get("liked_movies")):
                for g in RULE_GENRES:
                    m_g = re.search(rf"\b{re.escape(g)}(?:s|ies)?\b", low)
                    if m_g and not NEG_PREFIX_RE.search(low[max(0, m_g.start() - 25) : m_g.start()]):
                        out["genre"] = g
                        break

            if not out.get("studio") and not (out.get("liked") or out.get("liked_movies")):
                for st in RULE_STUDIOS:
                    m_s = re.search(rf"\b{re.escape(st.lower())}\b", low)
                    if m_s and not NEG_PREFIX_RE.search(low[max(0, m_s.start() - 25) : m_s.start()]):
                        out["studio"] = st
                        break

        return out

    # ------------------------------------------------------------ Reset Heuristic
    @staticmethod
    def _should_reset(state: DialogueState, dst: dict, message: str) -> bool:
        has_prior_context = bool(
            state.last_recommended
            or state.liked_movies
            or state.attr_constraints
            or state.theme_query
            or state.year_min is not None
            or state.year_max is not None
        )
        if not has_prior_context:
            return False

        intent = dst.get("intent", "recommend")
        msg_lower = (message or "").lower()
        liked = dst.get("liked") or dst.get("liked_movies") or []

        # Explicit "forget / start over" always resets
        if re.search(r"\b(forget|never\s*mind|start\s+over|new\s+search|something\s+completely\s+different)\b", msg_lower):
            return True

        # 2+ new liked movies signals a fresh taste profile unless explicitly additive
        if len(liked) >= 2 and not re.search(r"\b(also|as well|in addition)\b", msg_lower):
            return True

        if intent in ("accept_pivot", "reject_pivot", "reject_movies", "more"):
            return False

        # Fresh standalone recommendation request (even if previous turn ended in an abandoned clarification!)
        is_standalone_request = bool(
            re.search(r"^\s*(?:recommend|suggest)\s+me\b", msg_lower)
            or re.search(r"\b(?:can\s+you\s+recommend|what\s+else\s+do\s+you\s+recommend|what\s+other\s+similar)\b", msg_lower)
        )
        if is_standalone_request and not re.search(r"\b(also|too|as well)\b", msg_lower):
            return True

        # While answering a clarification question (before any recommendation has been made),
        # keep the current request (e.g., "Actually, I'd prefer something starring Clint Eastwood" keeps "western")
        if state.pending_clarification is not None and not state.last_recommended:
            c = dst.get("constraints") if isinstance(dst.get("constraints"), dict) else dst
            # Only reset if they explicitly replace an already-set genre with a different genre
            if c.get("genre") and "genre" in state.attr_constraints:
                return True
            return False

        if intent == "reset":
            return True

        if state.last_recommended:
            fresh_openers = (
                r"\b(?:what|how)\s+about\s+(?:some|a|an)\b",
                r"\b(?:actually|instead)\b",
            )
            if any(re.search(pat, msg_lower) for pat in fresh_openers):
                only_era_tweak = (
                    re.search(r"\bactually\b", msg_lower)
                    and not liked
                    and not dst.get("genre")
                    and not dst.get("director")
                    and not dst.get("actor")
                    and not dst.get("crew")
                    and not dst.get("theme")
                )
                if not only_era_tweak:
                    return True

        if intent != "recommend":
            return False

        is_additive = bool(re.search(r"\b(also|too|as well|prefer|only)\b", msg_lower))
        if state.last_recommended and not is_additive:
            return True

        c = dst.get("constraints") if isinstance(dst.get("constraints"), dict) else dst
        existing_descs = " ".join(v["desc"].lower() for v in state.attr_constraints.values())
        for slot in ("genre", "director", "actor", "crew", "studio", "country", "award"):
            val = c.get(slot)
            if val and str(val).lower() not in ("null", "none", ""):
                if (slot in state.attr_constraints or f"{slot}:" in existing_descs) and not is_additive:
                    return True

        return False

    # ------------------------------------------------------------ LLM Call: DST
    def _extract_dst(self, state: DialogueState, message: str) -> dict:
        last_bot = next((txt for role, txt in reversed(state.history) if role == "bot"), "(new conversation)")
        pending = state.pending_pivot.get("desc") if state.pending_pivot else "None"
        user_prompt = (
            f"Last bot message: {last_bot[:180]}\n"
            f"Pending bot proposal: {pending}\n"
            f"User: {message}\n"
            f"JSON:"
        )
        raw = self.llm_chat(DST_SYSTEM_PROMPT, user_prompt, 140)
        parsed = self._parse_json(raw)
        if not parsed:
            return {"intent": "refine" if state.active else "recommend"}
        return parsed

    @staticmethod
    def _parse_json(text: str) -> Optional[dict]:
        m = re.search(r"\{.*", text or "", re.S)
        if not m:
            return None
        s = m.group(0).strip()
        open_braces = s.count("{") - s.count("}")
        if open_braces > 0:
            s += "}" * open_braces
        s = s[: s.rfind("}") + 1]
        try:
            data = json.loads(s)
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None

    # ------------------------------------------------------------ State Update
    def _update_state(self, state: DialogueState, dst: dict, intent: str, message: str) -> set[str]:
        just_added_keys: set[str] = set()
        msg_lower = (message or "").lower()
        c = dst.get("constraints") if isinstance(dst.get("constraints"), dict) else dst

        # 0. Track waived clarification slot if user ignored/declined the bot's question
        if state.pending_clarification:
            clar_slot = state.pending_clarification.get("slot")
            if clar_slot and (
                NO_PREF_RE.search(msg_lower)
                or intent == "reject_pivot"
                or (clar_slot == "studio" and intent != "accept_pivot" and not c.get("studio"))
            ):
                state.waived_slots.add(clar_slot)
            state.pending_clarification = None

        # 1. Handle pending pivot acceptance or rejection
        if state.pending_pivot:
            starts_no = bool(re.match(r"^\s*(?:no|nope|nah)\b", msg_lower))
            if intent == "reject_pivot" or (starts_no and intent != "accept_pivot"):
                piv = state.pending_pivot
                state.pending_pivot = None
                if piv.get("pivot_id"):
                    state.rejected_pivots.add(piv["pivot_id"])
            elif intent == "accept_pivot":
                piv = state.pending_pivot
                state.pending_pivot = None
                if piv["type"] == "relax":
                    self._drop_constraint_key(state, piv["drop_key"])
                elif piv["type"] == "collaborator":
                    state.attr_constraints.clear()
                    state.attr_constraints["collaborator"] = {
                        "pairs": [(piv["pred"], piv["val_uri"])],
                        "desc": f"{piv['role']}: {piv['label']}",
                        "score": 12.0,
                    }
                    just_added_keys.add("collaborator")
                elif piv["type"] == "clarification_slot":
                    state.attr_constraints[piv["slot"]] = {
                        "pairs": [(piv["pred"], piv["val_uri"])],
                        "desc": f"{piv['slot']}: {piv['label']}",
                        "score": 12.0,
                    }
                    just_added_keys.add(piv["slot"])
            else:
                state.pending_pivot = None

        # 2. Handle "more", "something different", or rejected/watched movies
        slot_keys = (
            "genre", "director", "actor", "crew", "studio", "country", "award",
            "theme", "tag", "mood", "year_min", "year_max", "min_duration", "max_duration",
        )
        has_new_slot_in_dst = bool(
            dst.get("liked")
            or dst.get("liked_movies")
            or any(
                c.get(k) is not None and str(c.get(k)).lower() not in ("null", "none", "")
                for k in slot_keys
            )
        )
        asks_different = bool(
            re.search(
                r"\b(something\s+different|something\s+else|other\s+movies|different\s+movies|other\s+options)\b",
                msg_lower,
            )
        )
        if (
            (intent == "more" and not has_new_slot_in_dst)
            or dst.get("reject_all_last")
            or (asks_different and state.last_recommended)
        ):
            state.excluded_movies.update(state.last_recommended)

        norm_msg = norm(message)
        rejected_list = [
            str(t) for t in (dst.get("rejected") or dst.get("rejected_movies") or [])
            if t and fuzz.partial_ratio(norm(str(t)), norm_msg) >= 70
        ]
        for title in rejected_list:
            uri = self.kg.link_movie(title)
            if uri:
                state.excluded_movies.add(uri)

        # 3. Handle explicit relaxations (scoped to the same clause so another sentence's year isn't dropped)
        relaxed_year = False
        if intent != "reject_pivot":
            relax_items = [str(r) for r in (dst.get("relax") or []) if r]
            if RELAX_YEAR_RE.search(msg_lower):
                relax_items.append("__year__")
            for clause in re.split(r"[.?!]+", msg_lower):
                if re.search(r"\b(does\s*n't|does\s+not|don't|do\s+not|without|drop|remove|skip|relax|ignore|no\s+need)\b", clause):
                    for k, v in list(state.attr_constraints.items()):
                        label_part = v["desc"].split(":", 1)[-1].strip().lower()
                        if label_part and len(label_part) >= 4 and label_part in clause:
                            relax_items.append(k)
            for rkey in relax_items:
                state.pending_pivot = None
                self._drop_constraint_key(state, rkey)
                if rkey.strip().lower() in ("__year__", "year", "years", "decade", "era"):
                    relaxed_year = True

        # 4. Handle newly liked example movies with joint disambiguation
        liked_list = dst.get("liked") or dst.get("liked_movies") or []
        raw_liked = [
            str(t) for t in liked_list
            if t and fuzz.partial_ratio(norm(str(t)), norm_msg) >= 70
        ]
        if raw_liked:
            resolved_uris = self.kg.resolve_liked_movies(raw_liked)
            added_liked = False
            for uri in resolved_uris:
                if uri and uri not in state.liked_movies:
                    state.liked_movies.append(uri)
                    state.excluded_movies.add(uri)
                    added_liked = True
            if added_liked and len(state.liked_movies) >= 2:
                just_added_keys.update(self._induce_from_liked(state))

        # 5. Handle explicit positive constraints (with cross-role fallback so composers aren't lost!)
        for slot in ("genre", "director", "actor", "crew", "studio", "country", "award"):
            val = c.get(slot)
            if val and str(val).lower() not in ("null", "none", ""):
                if intent == "reject_pivot" and fuzz.partial_ratio(str(val).lower(), msg_lower) < 75:
                    continue
                pairs, resolved_role = self.kg.link_slot_value_with_role(slot, str(val))
                if pairs:
                    label = self.kg.label_of(pairs[0][1])
                    store_key = resolved_role if resolved_role in ("studio", "director", "actor", "genre") else slot
                    state.attr_constraints[store_key] = {
                        "pairs": pairs,
                        "desc": f"{resolved_role}: {label}",
                        "score": 25.0,
                    }
                    just_added_keys.add(store_key)

        # 6. Handle negative constraints ONLY when user actually expressed negation
        has_negation = bool(
            re.search(r"\b(no|not|without|except|avoid|never|don't|doesn't|hate|dislike|skip)\b", msg_lower)
        )
        if has_negation:
            for neg_key, slot in (
                ("exclude_genre", "genre"),
                ("exclude_actor", "actor"),
                ("exclude_director", "director"),
                ("exclude_country", "country"),
                ("exclude_studio", "studio"),
            ):
                val = c.get(neg_key)
                if val and str(val).lower() not in ("null", "none", ""):
                    pairs, _ = self.kg.link_slot_value_with_role(slot, str(val))
                    if pairs:
                        label = self.kg.label_of(pairs[0][1])
                        state.excluded_attr_constraints[neg_key] = {
                            "pairs": pairs,
                            "desc": f"no {label}",
                        }
                        self._drop_constraint_key(state, label)

        # 7. Handle free-form theme / mood / plot query
        theme_val = c.get("theme") or c.get("tag") or c.get("mood")
        if theme_val and str(theme_val).lower() not in ("null", "none", ""):
            if intent != "reject_pivot":
                state.theme_query = str(theme_val).strip()
                just_added_keys.add("__theme__")

        # 8. Update year bounds safely
        new_ymin = self._to_int(c.get("year_min"))
        new_ymax = self._to_int(c.get("year_max"))
        if intent != "reject_pivot" and not relaxed_year:
            if new_ymin is not None and new_ymax is not None:
                state.year_min, state.year_max = min(new_ymin, new_ymax), max(new_ymin, new_ymax)
                just_added_keys.add("__year__")
            elif new_ymin is not None:
                state.year_min = new_ymin
                if state.year_max is not None and state.year_min > state.year_max:
                    state.year_max = None
                just_added_keys.add("__year__")
            elif new_ymax is not None:
                state.year_max = new_ymax
                if state.year_min is not None and state.year_max < state.year_min:
                    state.year_min = None
                just_added_keys.add("__year__")

        # 9. Update duration bounds safely
        new_dmin = self._to_float(c.get("min_duration"))
        new_dmax = self._to_float(c.get("max_duration"))
        if intent != "reject_pivot":
            if new_dmin is not None and new_dmax is not None:
                state.min_duration, state.max_duration = min(new_dmin, new_dmax), max(new_dmin, new_dmax)
                just_added_keys.add("__duration__")
            elif new_dmin is not None:
                state.min_duration = new_dmin
                if state.max_duration is not None and state.min_duration > state.max_duration:
                    state.max_duration = None
                just_added_keys.add("__duration__")
            elif new_dmax is not None:
                state.max_duration = new_dmax
                if state.min_duration is not None and state.max_duration < state.min_duration:
                    state.min_duration = None
                just_added_keys.add("__duration__")

        return just_added_keys

    @staticmethod
    def _to_int(val) -> Optional[int]:
        if val is None:
            return None
        try:
            return int(val)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _to_float(val) -> Optional[float]:
        if val is None:
            return None
        try:
            return float(val)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _drop_constraint_key(state: DialogueState, key: str):
        kl = (key or "").strip().lower()
        if not kl:
            return
        if kl in ("__year__", "year", "years", "decade", "era"):
            state.year_min = None
            state.year_max = None
            return
        if kl in ("__duration__", "duration", "length", "runtime"):
            state.min_duration = None
            state.max_duration = None
            return
        if kl in ("__theme__", "theme", "mood", "plot", "topic"):
            state.theme_query = None
            return
        if key in state.attr_constraints:
            state.attr_constraints.pop(key, None)
            return
        if kl in state.attr_constraints:
            state.attr_constraints.pop(kl, None)
            return

        role_aliases = {
            "actor": ("actor", "cast member", "collaborator"),
            "actress": ("actor", "cast member", "collaborator"),
            "cast": ("actor", "cast member", "collaborator"),
            "director": ("director",),
            "award": ("award",),
            "genre": ("genre",),
            "studio": ("studio", "production studio"),
        }
        tokens = role_aliases.get(kl, (kl,))
        for k, v in list(state.attr_constraints.items()):
            if any(t in k.lower() or t in v["desc"].lower() for t in tokens):
                state.attr_constraints.pop(k, None)

    def _induce_from_liked(self, state: DialogueState) -> set[str]:
        for k in list(state.attr_constraints.keys()):
            if k.startswith("induced_"):
                state.attr_constraints.pop(k, None)

        ind = self.kg.find_common_attributes(state.liked_movies)
        shared = ind["shared_attrs"]
        decade = ind["shared_decade"]

        non_lang = [s for s in shared if not s[0].endswith("/P364")]
        pool = non_lang if non_lang else shared

        chosen = []
        award_count = 0
        for item in pool:
            pred = item[0]
            is_award = pred in (P_AWARD, P_NOMINATED)
            if is_award and award_count >= 1:
                continue
            chosen.append(item)
            if is_award:
                award_count += 1
            if len(chosen) == 2:
                break

        if len(chosen) == 2 and not any(c[0] in PERSON_PREDS for c in chosen):
            person_item = next((x for x in pool if x[0] in PERSON_PREDS), None)
            if person_item is not None:
                chosen[1] = person_item

        added_keys = set()
        for i, (pred, val_uri, score, desc) in enumerate(chosen):
            key = f"induced_{i}_{'award' if pred in (P_AWARD, P_NOMINATED) else pred.rsplit('/', 1)[-1]}"
            state.attr_constraints[key] = {
                "pairs": [(pred, val_uri)],
                "desc": desc,
                "score": score,
            }
            added_keys.add(key)

        if decade and state.year_min is None and state.year_max is None:
            if len(chosen) <= 1 or all("genre" in s[3] for s in chosen[:1]):
                state.year_min, state.year_max = decade
                added_keys.add("__year__")

        return added_keys

    # ------------------------------------------------------------ Natural Descriptions
    @staticmethod
    def _pluralize_genre(val: str) -> str:
        low = val.lower()
        if low.endswith("s"):
            return val
        if low.endswith("y") and len(val) >= 2 and low[-2] not in "aeiou":
            return val[:-1] + "ies"
        return val + "s"

    @classmethod
    def _humanize_desc(cls, desc: str) -> str:
        if ":" not in desc:
            return desc
        role, val = [x.strip() for x in desc.split(":", 1)]
        role_low = role.lower()
        if role_low == "genre":
            return cls._pluralize_genre(val)
        if role_low == "director":
            return f"directed by {val}"
        if role_low in ("actor", "cast member"):
            return f"starring {val}"
        if role_low == "costume designer":
            return f"costume design by {val}"
        if role_low == "screenwriter":
            return f"written by {val}"
        if role_low == "composer":
            return f"music by {val}"
        if role_low == "cinematographer":
            return f"cinematography by {val}"
        if role_low == "producer":
            return f"produced by {val}"
        if role_low == "editor":
            return f"edited by {val}"
        if role_low in ("studio", "production studio"):
            return f"produced by {val}"
        if role_low in ("country", "country of origin"):
            return f"from {val}"
        if role_low in ("award", "award nomination"):
            return f"{val}"
        return f"{role} {val}"

    @staticmethod
    def _year_desc(state: DialogueState) -> str:
        if state.year_min and state.year_max and state.year_max >= 2027:
            return f"from {state.year_min} or later"
        if state.year_min and state.year_max and state.year_min == state.year_max - 9:
            return f"from the {state.year_min}s"
        if state.year_min and state.year_max:
            return f"from {state.year_min} to {state.year_max}"
        if state.year_min:
            return f"from {state.year_min} or later"
        if state.year_max:
            return f"from {state.year_max} or earlier"
        return ""

    @staticmethod
    def _duration_desc(state: DialogueState) -> str:
        if state.min_duration is not None and state.max_duration is not None:
            return f"{int(state.min_duration)}–{int(state.max_duration)} minutes long"
        if state.max_duration is not None:
            return f"under {int(state.max_duration)} minutes"
        if state.min_duration is not None:
            return f"at least {int(state.min_duration)} minutes long"
        return ""

    def _build_reasons(self, state: DialogueState) -> list[str]:
        reasons = []
        seen_entities = set()
        for v in state.attr_constraints.values():
            ent_uri = v["pairs"][0][1] if v.get("pairs") else v["desc"]
            if ent_uri not in seen_entities:
                seen_entities.add(ent_uri)
                reasons.append(self._humanize_desc(v["desc"]))
        if state.theme_query:
            reasons.append(f"matching the theme '{state.theme_query}'")
        ydesc = self._year_desc(state)
        if ydesc:
            reasons.append(ydesc)
        if self.kg.has_duration_data:
            ddesc = self._duration_desc(state)
            if ddesc:
                reasons.append(ddesc)
        for v in state.excluded_attr_constraints.values():
            reasons.append(v["desc"])
        return reasons

    # ------------------------------------------------------------ Dialogue Policy
    def _run_policy(
        self,
        state: DialogueState,
        intent: str,
        just_added_keys: set[str],
        message: str = "",
    ) -> dict:
        groups = [v["pairs"] for v in state.attr_constraints.values()]
        neg_groups = [v["pairs"] for v in state.excluded_attr_constraints.values()]
        has_any_filter = bool(
            groups
            or neg_groups
            or state.theme_query
            or state.year_min is not None
            or state.year_max is not None
            or state.max_duration is not None
            or state.min_duration is not None
        )
        want_short = (
            not self.kg.has_duration_data
            and state.max_duration is not None
            and state.max_duration < 90
        )

        if not has_any_filter and state.liked_movies:
            candidates = []
        else:
            candidates = self.kg.filter_movies(
                attr_constraints=groups,
                year_min=state.year_min,
                year_max=state.year_max,
                max_duration=state.max_duration,
                min_duration=state.min_duration,
                exclude_uris=state.excluded_movies,
                exclude_attr_constraints=neg_groups,
                include_shorts=want_short,
            )

        # Conflict-driven auto-switch when new explicit preferences clash with an older completed search
        new_explicit = {k for k in just_added_keys if not k.startswith("induced_")}
        if not candidates and new_explicit and state.last_recommended:
            new_attr_keys = {k for k in new_explicit if k in state.attr_constraints}
            new_groups = [state.attr_constraints[k]["pairs"] for k in new_attr_keys]
            n_ymin = state.year_min if "__year__" in new_explicit else None
            n_ymax = state.year_max if "__year__" in new_explicit else None
            n_dmin = state.min_duration if "__duration__" in new_explicit else None
            n_dmax = state.max_duration if "__duration__" in new_explicit else None
            n_theme = state.theme_query if "__theme__" in new_explicit else None
            if new_groups or n_ymin is not None or n_ymax is not None or n_theme:
                new_only_cands = self.kg.filter_movies(
                    attr_constraints=new_groups,
                    year_min=n_ymin,
                    year_max=n_ymax,
                    max_duration=n_dmax,
                    min_duration=n_dmin,
                    exclude_uris=set(),
                    exclude_attr_constraints=neg_groups,
                    include_shorts=bool(n_dmax is not None and n_dmax < 90),
                )
                if new_only_cands:
                    state.liked_movies.clear()
                    state.last_recommended.clear()
                    state.excluded_movies.clear()
                    state.rejected_pivots.clear()
                    state.waived_slots.clear()
                    state.clarification_count = 0
                    state.attr_constraints = {k: state.attr_constraints[k] for k in new_attr_keys}
                    state.year_min, state.year_max = n_ymin, n_ymax
                    state.min_duration, state.max_duration = n_dmin, n_dmax
                    state.theme_query = n_theme
                    groups = new_groups
                    candidates = new_only_cands
                    intent = "recommend"

        if candidates and state.theme_query:
            candidates = self.kg.rank_by_theme(candidates, state.theme_query, top_k=20)

        # Case 1: Broad pool -> ASK_CLARIFICATION (never re-ask waived/filled slots or neutral replies)
        is_no_pref = bool(NO_PREF_RE.search(message or ""))
        should_clarify = (
            len(candidates) > 35
            and not is_no_pref
            and not state.liked_movies
            and not state.theme_query
            and len(state.active_slot_names()) <= 1
            and (
                (state.clarification_count == 0 and intent == "recommend")
                or (state.clarification_count == 1 and bool(just_added_keys))
            )
        )
        if should_clarify:
            clar = self.kg.pick_clarification(
                candidates,
                state.active_slot_names(),
                state.waived_slots,
            )
            if clar:
                state.clarification_count += 1
                state.pending_clarification = clar
                suggested = clar.get("suggested")
                if suggested:
                    state.pending_pivot = {
                        "type": "clarification_slot",
                        "slot": clar["slot"],
                        "pred": suggested["pred"],
                        "val_uri": suggested["val_uri"],
                        "label": suggested["label"],
                        "desc": f"{clar['slot']}: {suggested['label']}",
                        "pivot_id": f"clar:{clar['slot']}:{suggested['val_uri']}",
                    }
                return {
                    "type": "ASK_CLARIFICATION",
                    "question": clar["question"],
                }

        # Case 2: Unseen candidates available -> RECOMMEND
        if candidates:
            if state.liked_movies and not state.theme_query:
                candidates = self.kg.cf_boost_candidates(candidates, state.liked_movies)

            # Prioritize verified KG short films (< 40 min) when user asked for a short movie
            duration_note = ""
            if want_short:
                shorts = [u for u in candidates if u in self.kg.short_films]
                if shorts:
                    others = [u for u in candidates if u not in self.kg.short_films]
                    candidates = shorts + others
                    n_short_shown = min(len(shorts), 3)
                    if n_short_shown >= min(len(candidates), 3):
                        duration_note = (
                            f"My database doesn't store exact runtimes, but these are listed as short films "
                            f"(under {SHORT_MINUTES_THRESHOLD} minutes)."
                        )
                    else:
                        duration_note = (
                            "My database doesn't store exact runtimes; the first option is a verified short film, "
                            "but please check the lengths of the others."
                        )
                else:
                    duration_note = "My database doesn't include movie runtimes, so I couldn't filter by exact length."
            elif not self.kg.has_duration_data and (state.max_duration is not None or state.min_duration is not None):
                duration_note = "My database doesn't include movie runtimes, so I couldn't filter by exact length."

            # List the full set when it is small (<= 8 for explicit filters, <= 5 for liked induction)
            small_cap = 8 if not state.liked_movies else 5
            n_show = len(candidates) if len(candidates) <= small_cap else 3
            top = candidates[:n_show]
            state.last_recommended = top

            titles = [self.kg.label_of(u) for u in top]
            movies_info = [
                f"{self.kg.label_of(u)} ({self.kg.movies[u]['year']})"
                if self.kg.movies[u]["year"]
                else self.kg.label_of(u)
                for u in top
            ]
            return {
                "type": "RECOMMEND",
                "titles": titles,
                "movies": movies_info,
                "reasons": self._build_reasons(state),
                "note": duration_note,
            }

        # Case 3 & 4: Zero unseen candidates -> pivot / relaxation order depends on intent
        if has_any_filter:
            if intent == "reject_movies":
                action = (
                    self._try_collaborator_pivot(state, groups, neg_groups)
                    or self._try_relaxation(state, just_added_keys, neg_groups)
                )
            else:
                action = (
                    self._try_relaxation(state, just_added_keys, neg_groups)
                    or self._try_collaborator_pivot(state, groups, neg_groups)
                )
            if action:
                return action

        # Case 4.5: Collaborative filtering + KG fallback when user gave liked movies
        if state.liked_movies:
            cf_hits = self.kg.cf_similar_movies(
                state.liked_movies,
                exclude_uris=state.excluded_movies,
                limit=3,
            )
            if cf_hits:
                top = [u for u, _ in cf_hits]
                state.last_recommended = top
                liked_names = ", ".join(self.kg.label_of(u) for u in state.liked_movies[:3])
                titles = [self.kg.label_of(u) for u in top]
                movies_info = [
                    f"{self.kg.label_of(u)} ({self.kg.movies[u]['year']})"
                    if self.kg.movies[u]["year"]
                    else self.kg.label_of(u)
                    for u in top
                ]
                return {
                    "type": "RECOMMEND",
                    "titles": titles,
                    "movies": movies_info,
                    "reasons": [f"highly rated by viewers who also enjoyed {liked_names}"],
                    "note": "",
                }

            kg_hits, kg_reason = self.kg.kg_similar_movies(
                state.liked_movies[0],
                exclude_uris=state.excluded_movies,
                exclude_attr_constraints=neg_groups,
                limit=3,
            )
            if kg_hits:
                state.last_recommended = kg_hits
                titles = [self.kg.label_of(u) for u in kg_hits]
                movies_info = [
                    f"{self.kg.label_of(u)} ({self.kg.movies[u]['year']})"
                    if self.kg.movies[u]["year"]
                    else self.kg.label_of(u)
                    for u in kg_hits
                ]
                return {
                    "type": "RECOMMEND",
                    "titles": titles,
                    "movies": movies_info,
                    "reasons": [self._humanize_desc(kg_reason)] if kg_reason else [],
                    "note": "",
                }

        # Case 5: Truly no matches
        return {
            "type": "NO_RESULTS",
            "reasons": self._build_reasons(state),
        }

    def _try_relaxation(
        self,
        state: DialogueState,
        just_added_keys: set[str],
        neg_groups: list,
    ) -> Optional[dict]:
        relaxable: list[tuple[int, int, float, str, str]] = []
        for k, v in state.attr_constraints.items():
            is_fresh_explicit = 1 if (k in just_added_keys and not k.startswith("induced_")) else 0
            prio = 0 if "award" in k else (2 if k.startswith("induced_") else 3)
            score = float(v.get("score", 10.0))
            relaxable.append((is_fresh_explicit, prio, score, k, self._humanize_desc(v["desc"])))
        if self.kg.has_duration_data and (state.max_duration is not None or state.min_duration is not None):
            is_fresh = 1 if "__duration__" in just_added_keys else 0
            relaxable.append((is_fresh, 1, 0.0, "__duration__", self._duration_desc(state)))
        if state.year_min is not None or state.year_max is not None:
            is_fresh = 1 if "__year__" in just_added_keys else 0
            relaxable.append((is_fresh, 2, 0.0, "__year__", self._year_desc(state)))
        if state.theme_query:
            is_fresh = 1 if "__theme__" in just_added_keys else 0
            relaxable.append((is_fresh, 1, 0.0, "__theme__", f"theme '{state.theme_query}'"))

        if len(relaxable) < 2:
            return None

        relaxable.sort(key=lambda x: (x[0], x[1], x[2]))
        for _, _, _, drop_key, dropped_desc in relaxable:
            pivot_id = f"relax:{drop_key}"
            if pivot_id in state.rejected_pivots:
                continue
            reduced_groups = [
                v["pairs"] for k, v in state.attr_constraints.items() if k != drop_key
            ]
            r_ymin = None if drop_key == "__year__" else state.year_min
            r_ymax = None if drop_key == "__year__" else state.year_max
            r_dmin = None if drop_key == "__duration__" else state.min_duration
            r_dmax = None if drop_key == "__duration__" else state.max_duration

            relaxed_cands = self.kg.filter_movies(
                attr_constraints=reduced_groups,
                year_min=r_ymin,
                year_max=r_ymax,
                max_duration=r_dmax,
                min_duration=r_dmin,
                exclude_uris=state.excluded_movies,
                exclude_attr_constraints=neg_groups,
            )
            if relaxed_cands:
                kept_descs = []
                seen_ents = set()
                for _, _, _, k, desc in relaxable:
                    if k == drop_key:
                        continue
                    v = state.attr_constraints.get(k)
                    ent_id = v["pairs"][0][1] if (v and v.get("pairs")) else desc
                    if ent_id not in seen_ents:
                        seen_ents.add(ent_id)
                        kept_descs.append(desc)

                state.pending_pivot = {
                    "type": "relax",
                    "drop_key": drop_key,
                    "pivot_id": pivot_id,
                    "desc": f"relax {dropped_desc} and keep {', '.join(kept_descs)}",
                }
                return {
                    "type": "PROPOSE_RELAXATION",
                    "dropped": dropped_desc,
                    "kept": kept_descs,
                    "from_liked": bool(state.liked_movies),
                }
        return None

    def _try_collaborator_pivot(
        self,
        state: DialogueState,
        groups: list,
        neg_groups: list,
    ) -> Optional[dict]:
        all_matching_including_watched = self.kg.filter_movies(
            attr_constraints=groups,
            year_min=state.year_min,
            year_max=state.year_max,
            max_duration=state.max_duration,
            min_duration=state.min_duration,
            exclude_uris=set(),
            exclude_attr_constraints=neg_groups,
        )
        if not all_matching_including_watched:
            return None
        rejected_collabs = {
            tuple(pid.split(":", 2)[1:])
            for pid in state.rejected_pivots
            if pid.startswith("collab:")
        }
        already_constrained = {
            val_uri for v in state.attr_constraints.values() for _, val_uri in v.get("pairs", [])
        }
        collab = self.kg.find_frequent_collaborator(
            all_matching_including_watched,
            exclude_uris=state.excluded_movies,
            year_min=state.year_min,
            year_max=state.year_max,
            max_duration=state.max_duration,
            min_duration=state.min_duration,
            excluded_collabs=rejected_collabs,
            exclude_attr_constraints=neg_groups,
            exclude_person_uris=already_constrained,
        )
        if not collab:
            return None
        pivot_id = f"collab:{collab['pred']}:{collab['val_uri']}"
        state.pending_pivot = {
            "type": "collaborator",
            "pred": collab["pred"],
            "val_uri": collab["val_uri"],
            "label": collab["label"],
            "role": collab["role"],
            "pivot_id": pivot_id,
            "desc": f"pivot to {collab['role']} {collab['label']}",
        }
        return {
            "type": "PROPOSE_COLLABORATOR",
            "person": collab["label"],
            "role": collab["role"],
        }

    # ------------------------------------------------------------ Grounded NLG
    def _reply_chitchat(self, user_msg: str) -> str:
        if self.use_llm_nlg:
            prompt = (
                f"User said: {user_msg}\n"
                "Reply warmly in 1 short sentence as a movie recommendation assistant."
            )
            out = self.llm_chat(
                "You are a friendly movie assistant. Reply briefly in 1 sentence without inventing movie facts.",
                prompt,
                50,
            )
            if out and len(out) <= 220:
                return out
        return "You're welcome! Let me know whenever you'd like another movie recommendation."

    def _render_reply(self, action: dict) -> str:
        if self.use_llm_nlg and action["type"] == "RECOMMEND":
            llm_out = self._render_with_llm(action)
            if llm_out:
                return llm_out
        return self._format_reply_template(action)

    def _render_with_llm(self, action: dict) -> Optional[str]:
        if action["type"] != "RECOMMEND":
            return None

        payload = {
            "new_recommendations": action["movies"],
            "why_they_match": action.get("reasons") or [],
        }
        if action.get("note"):
            payload["note"] = action["note"]

        facts_json = json.dumps(payload)
        user_prompt = f"Facts: {facts_json}\nReply:"
        raw = self.llm_chat(NLG_SYSTEM_PROMPT, user_prompt, 120)
        if not raw:
            return None
        reply = re.sub(r"\s+", " ", raw.replace("**", "").replace("*", "").replace("#", "")).strip().strip('"')
        if not reply or len(reply) > 480:
            return None

        # Reject backwards phrasing ("If you enjoyed <recommended movie>...")
        first_title = (action.get("titles") or [""])[0]
        if first_title and re.match(
            r"^\s*if\s+you\s+(?:enjoyed|loved|liked|appreciate)\b", reply, re.IGNORECASE
        ):
            first_clause = reply.split(",")[0]
            if norm(first_title) in norm(first_clause):
                return None

        # Verify every recommended title appears verbatim
        norm_reply = norm(reply)
        for title in action.get("titles") or []:
            if norm(title) not in norm_reply:
                return None

        # Reject any hallucinated 4-digit year not present in the facts
        allowed_years = set(re.findall(r"\b(1[89]\d\d|20\d\d)\b", facts_json))
        for yr in re.findall(r"\b(1[89]\d\d|20\d\d)\b", reply):
            if yr not in allowed_years:
                return None

        # Append note deterministically if the LLM omitted it
        note = action.get("note") or ""
        if note and "runtime" not in reply.lower() and "short film" not in reply.lower():
            reply = f"{reply} {note}"

        return reply

    @staticmethod
    def _join_list(items: list[str]) -> str:
        if not items:
            return ""
        if len(items) == 1:
            return items[0]
        return ", ".join(items[:-1]) + " and " + items[-1]

    def _format_reply_template(self, action: dict) -> str:
        atype = action["type"]

        if atype == "ASK_CLARIFICATION":
            return action["question"]

        if atype == "RECOMMEND":
            movies_str = self._join_list(action["movies"])
            reasons = action.get("reasons") or []
            if reasons:
                reason_str = self._join_list(reasons)
                templates = [
                    f"Based on your preference for {reason_str}, I recommend {movies_str}.",
                    f"Since you're looking for {reason_str}, you might enjoy {movies_str}.",
                    f"Here are some great matches ({reason_str}): {movies_str}.",
                ]
            else:
                templates = [
                    f"I recommend checking out {movies_str}.",
                    f"You might enjoy {movies_str}.",
                ]
            reply = random.choice(templates)
            if action.get("note"):
                reply = f"{reply} {action['note']}"
            return reply

        if atype == "PROPOSE_RELAXATION":
            kept = action["kept"]
            kept_str = self._join_list(kept)
            dropped_str = action["dropped"]
            all_str = self._join_list(kept + [dropped_str])
            quant = "both of" if len(kept) == 1 else "all of"
            lead = (
                f"Those movies share {all_str}, and there are no other unseen films matching {quant} them."
                if action.get("from_liked")
                else f"There are no other unseen films matching {all_str}."
            )
            return (
                f"{lead} Would you like recommendations for {kept_str} "
                f"even without the {dropped_str} constraint?"
            )

        if atype == "PROPOSE_COLLABORATOR":
            person = action["person"]
            role = action["role"]
            return (
                f"Since you've already seen those films, many of them also feature {role} {person}. "
                f"Do you like {person}'s work?"
            )

        return (
            "I couldn't find any other unseen movies matching all of those criteria. "
            "Would you like to relax one of your preferences or try a different genre, actor, or director?"
        )