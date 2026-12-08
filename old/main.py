import argparse
import json
import os
import random
import re
import sys
import threading
import time
import unicodedata
from collections import defaultdict
from itertools import islice

import spacy
from rapidfuzz import fuzz, process
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDFS
from sentence_transformers import SentenceTransformer, util
from speakeasypy import Chatroom, EventType, Speakeasy, get_logger

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "additional_files"))
try:
    from guardrails import Guardrails, MASK_MIN_SCORE, SAFE, OUT_OF_SCOPE, UNSAFE
    from kg_index import MovieKGIndex
    from recommender import MovieRecommender
except ImportError:
    Guardrails, MASK_MIN_SCORE = None, 90
    SAFE, OUT_OF_SCOPE, UNSAFE = "safe_in_scope", "out_of_scope", "unsafe"

HOST = "https://speakeasy.ifi.uzh.ch"

BOT_USERNAME = "ScarletBouncingOtter"
BOT_PASSWORD = "T0jFRpTV"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CANDIDATE_DB_PATHS = [
    os.path.join(BASE_DIR, "graph.nt"),
    "/Users/jagoda/Desktop/Project Submission 4/new_gemini/graph.nt",
    os.path.join(BASE_DIR, "..", "..", "data", "space_mounts", "atai-hs26", "dataset", "graph.nt"),
    os.path.join(BASE_DIR, "..", "data", "space_mounts", "atai-hs26", "dataset", "graph.nt"),
    "/files/data/space_mounts/atai-hs26/dataset/graph.nt",
    "/space-mounts/atai-hs26/dataset/graph.nt",
    "/space_mounts/atai-hs26/dataset/graph.nt",
]
DB_PATH = next((p for p in CANDIDATE_DB_PATHS if os.path.exists(p)), CANDIDATE_DB_PATHS[0])

logger = get_logger("speakeasy_bot")

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
MODES = {
    "llm": ["llm"],
    "rules": ["rules"],
    "llm_first": ["llm", "rules"],
    "rules_first": ["rules", "llm"],
}
DEFAULT_MODE = "rules"
AGENT_QA_MODE = "rules"

# Override via env var if needed, e.g. ATAI_MODEL=Qwen/Qwen3.5-4B python main.py
LLM_NAME = os.environ.get("ATAI_MODEL", "Qwen/Qwen3.5-2B")
INCLUDE_GUARD_TAGS = False
USE_GUARDRAILS = True        # Set False only if guardrails are explicitly out of scope
USE_LLM_NLG = True           # Set False on slow CPUs to halve response latency

MIN_ENTITY_SCORE = 72
EXCLUDE_MIN_SCORE = 80
MAX_MENTIONS = 6
RANK_MARGIN = 8
MAX_ANSWERS = 10
FALLBACK_ANSWER = "Sorry, I could not find an answer to that question."
ANSWER_OPENERS = [
    "The answer is {a}.",
    "That would be {a}.",
    "According to my knowledge, the answer is {a}.",
    "Based on what I found, the answer is {a}.",
]

try:
    from rag import RAG
except ImportError:
    RAG = None

# Obvious non-AI off-topic queries that stay out_of_scope immediately (no extra LLM call)
HARD_NON_RAG_OOS_RE = re.compile(
    r"\b(weather|forecast|recipe|recipes|bake|restaurants?|hotels?|flights?|vacation|"
    r"sudoku|tell (me )?a joke|world cup|football|soccer|nba|"
    r"homework|assignment|essay|thesis|lab report|cover letter|"
    r"python|javascript|java code|c\+\+|write (me )?(a |some )?(code|function|program|script|poem|letter|email))\b",
    re.IGNORECASE,
)

# Broad cues used ONLY when a message was marked safe_in_scope (e.g. "AI-generated actors")
# so we double-check whether it actually belongs to RAG instead of MovieRecommender
AI_OVERLAP_HINT_RE = re.compile(
    r"\b(ai|a\.i\.|artificial\s+intelligence|ai\s+act|ethic\w*|regulat\w*|law|legal|"
    r"pope|leo\s+xiv|magnifica|humanitas|encyclical|vatican|dignity|biometric|deepfake\w*|"
    r"high[- ]risk|gpai|governance|course\s+script|rag|chatbot\w*|llm\w*)\b",
    re.IGNORECASE,
)

RAG_ROUTER_PROMPT = """Decide if the user's message should be routed to the AI Ethics & Regulation document QA system (RAG).
Answer YES if the message asks about ANY of these:
- AI regulation, governance, or law (especially the EU Artificial Intelligence Act / AI Act, risk tiers, prohibited AI, fines, providers, deployers, transparency, biometric systems, GPAI, compliance)
- AI ethics, human dignity, society, labor, or Pope Leo XIV's encyclical "Magnifica Humanitas"
- Course concepts about AI, chatbots, RAG, knowledge graphs, or guardrails
- A direct follow-up to a previous RAG question shown in context

Answer NO if the message is about:
- Movies, films, actors, directors, or movie recommendations (EVEN sci-fi movies about AI like "Ex Machina" or "A.I. Artificial Intelligence")
- Unrelated general topics (geography, weather, cooking, sports, coding, math, history trivia)

Reply with exactly one word: YES or NO."""

WDT = "http://www.wikidata.org/prop/direct/"
WD_PROP_PREFIX = "http://www.wikidata.org/prop/"
RDFS_LABEL = str(RDFS.label)

ATAI = "http://ddis.ch/atai/"
P_TAG = ATAI + "tag"
P_RATING = ATAI + "rating"
P_RELEASE = WDT + "P577"
P_BIRTH = WDT + "P569"
P_DURATION = WDT + "P2047"
P_BOX_OFFICE = WDT + "P2142"
FILM_CLASS = "http://www.wikidata.org/entity/Q11424"
RESTRICT_TO_FILMS = False
MOVIE_ENTITY_PREDS = [WDT + p for p in ("P57", "P58", "P86", "P161", "P162", "P344", "P1040")]


def puri(key):
    return key if key.startswith("http") else WDT + key


RELATION_KEYWORDS = {
    "P57": ["director", "directed", "direct", "directing"],
    "P58": ["screenplay", "screenwriter", "writer", "wrote", "write", "written"],
    "P495": ["country of origin", "country", "origin"],
    "P577": ["release date", "publication date", "released", "release", "come out", "came out",
             "premiere", "premiered"],
    "P166": ["award", "receive", "received", "won", "win"],
    "P1411": ["nominated for", "nominated", "nomination"],
    "P86": ["composer", "composed", "compose", "music"],
    "P161": ["actor", "actress", "cast", "starring", "starred", "star", "played", "play", "acted",
             "act in", "appeared", "appear", "been in", "act", "performs", "performed in"],
    "P136": ["genre", "type"],
    "P162": ["producer", "produced", "produce"],
    "P1431": ["executive producer"],
    "P344": ["director of photography", "cinematographer", "cinematography", "photography"],
    "P1040": ["editor", "edited"],
    "P2554": ["production designer"],
    "P2515": ["costume designer"],
    "P272": ["production company", "studio"],
    "P750": ["distributed by", "distribution platform", "distribution company", "distributor",
             "distributed", "distribute"],
    "P437": ["distribution format"],
    "P4969": ["derivative work", "remake"],
    "P144": ["based on", "adapted from"],
    "P921": ["main subject"],
    "P345": ["imdb identifier", "imdb id", "imdb"],
    "P2142": ["box office", "gross", "revenue"],
    "P156": ["followed by", "sequel"],
    "P155": ["preceded by", "prequel"],
    "P674": ["characters", "character"],
    "P364": ["original language", "language"],
    "P915": ["filming location", "filmed", "shot"],
    "P840": ["narrative location", "takes place", "take place", "taking place", "set in"],
    "P19": ["place of birth", "birthplace", "born in"],
    "P569": ["date of birth", "birthday", "born"],
    "P570": ["date of death", "died"],
    "P27": ["citizenship", "nationality", "citizen"],
    "P26": ["spouse", "married", "wife", "husband"],
    "P25": ["mother"],
    "P22": ["father"],
    "P2047": ["duration", "runtime", "length"],
    "P106": ["occupation", "profession"],
    P_TAG: ["user tag", "tag"],
    P_RATING: ["user rating", "average rating", "audience rating"],
}

RELATION_PATTERNS = [
    (r"\bwhere\b.*\bborn\b", WDT + "P19"),
    (r"\bwhen\b.*\bborn\b", WDT + "P569"),
    (r"\bwhen\b.*\bdie[ds]?\b", WDT + "P570"),
    (r"\bhow long\b", WDT + "P2047"),
    (r"\bwhen\b.*\b(?:release[ds]?|come out|came out|premiere[ds]?)\b", WDT + "P577"),
]

QUESTION_WORDS = {"who", "what", "which", "when", "where", "how", "why", "is", "are", "was", "were",
                  "did", "do", "does", "name", "list", "tell", "give", "show", "please"}
STOP_CHUNKS = {"who", "what", "which", "when", "where", "how", "movie", "movies", "film", "films",
               "country", "countries", "award", "awards", "origin", "composer", "screenplay",
               "director", "actor", "actors", "genre", "date", "release date", "the movie",
               "the film", "the actor", "the director", "the date", "the genre"}

QUOTE_RE = re.compile(r"(?<!\w)(['\"“‘])(.+?)['\"”’](?!\w)")
CONNECTORS = {"of", "the", "and", "in", "on", "at", "for", "to", "a", "an", "de", "la", "le", "von", "van", "by"}
FILLER_WORDS = {"who", "what", "which", "when", "where", "is", "are", "was", "were", "did", "do", "does",
                "the", "a", "an", "of", "in", "by", "for", "to", "movie", "movies", "film", "films",
                "has", "have", "had", "that", "with", "name", "list", "tell", "me", "give", "show", "please",
                "made", "make", "makes"}
NEG_RE = re.compile(
    r"[,\s]*\b(?:excluding|except(?:\s+for)?|but\s+not|and\s+not|other\s+than|apart\s+from"
    r"|aside\s+from|besides|(?:(?:that|who|which)\s+)?(?:is|are|was|were)\s+not"
    r"|(?:(?:that|who|which)\s+)?(?:isn't|aren't|wasn't|weren't)|not)\b\s+(['\"]?)(.+?)\1\s*[?.!]*$",
    re.IGNORECASE,
)

SORT_WORDS = {
    "most recent": ("DESC", "date"), "earliest": ("ASC", "date"), "oldest": ("ASC", "date"),
    "first": ("ASC", "date"), "latest": ("DESC", "date"), "newest": ("DESC", "date"),
    "youngest": ("DESC", "date"), "last": ("DESC", "date"),
    "shortest": ("ASC", "duration"), "longest": ("DESC", "duration"),
    "highest": ("DESC", "number"), "lowest": ("ASC", "number"),
    "best rated": ("DESC", "number"), "top rated": ("DESC", "number"), "worst rated": ("ASC", "number"),
}
SORT_RE = re.compile(
    r"\b(most recent|earliest|oldest|youngest|latest|newest|shortest|longest|highest|lowest"
    r"|(?:best|top|worst)[\s-]+rated|first|last)\b"
    r"(?:\s+(?:release|released|publication|user|average|audience|imdb))*(?:\s+(?:date|rating|score))?",
    re.IGNORECASE,
)
COUNT_RE = re.compile(r"\bhow many\b", re.IGNORECASE)
YEAR_RE = re.compile(r"\b(after|before|since|in|from|during|until|on)\s+(\d{4}(?:-\d{2}-\d{2})?)\b",
                     re.IGNORECASE)
YEAR_OPS = {"after": ">", "since": ">=", "before": "<", "in": "=", "from": "=", "during": "=", "until": "<=", "on": "="}
FILLER_RE = re.compile(
    r"\b(who|what|which|when|where|is|are|was|were|did|do|does|the|a|an|of|in|by|for|to|"
    r"movie|movies|film|films)\b", re.IGNORECASE)

CMP_WORDS = ("below|under|less than|lower than|fewer than|above|over|greater than|higher than|"
             "more than|at least|at most|exactly|equal to|of")
CMP_OPS = {"below": "<", "under": "<", "less than": "<", "lower than": "<", "fewer than": "<",
           "above": ">", "over": ">", "greater than": ">", "higher than": ">", "more than": ">",
           "at least": ">=", "at most": "<=", "exactly": "=", "equal to": "=", "of": "="}
FLIP_OPS = {">": "<=", "<": ">=", ">=": "<", "<=": ">", "=": "!="}
RATING_FILTER_RE = re.compile(
    rf"\b(?:(?:user|average|audience)\s+)?(?:rating|score)\s+(?:of\s+)?(?:({CMP_WORDS})\s+)?(\d+(?:\.\d+)?)\b"
    rf"|\brated\s+(?:({CMP_WORDS})\s+)?(\d+(?:\.\d+)?)\b", re.IGNORECASE)
FILTER_FILLER = {"which", "what", "how", "many", "movies", "movie", "films", "film", "were", "was", "are", "is",
                 "did", "do", "does", "not", "no", "have", "has", "had", "having", "with", "a", "an", "the",
                 "released", "published", "premiered", "came", "out", "come", "made", "user", "average",
                 "audience", "rating", "ratings", "score", "that", "list", "name", "give", "me", "show", "all",
                 "of", "rated", "receive", "received", "got", "without", "and", "n't", "didn't", "don't",
                 "doesn't", "release", "date", "please"}

LLM_SYSTEM_PROMPT = """Extract the entity mention, the relation, and the optional excluded entity from the question.
Copy the entity exactly as written in the question, even if it looks misspelled.
Relation: the property being asked about, as a short noun phrase (e.g. "date of birth", "mother", "screenwriter", "country of origin").
Exclude: the entity the question wants left out of the answer (after words like "excluding", "except", "but not", "not"), or null.
Sort: "ASC" (earliest/oldest), "DESC" (latest/newest) or null.
Reply with JSON only: {"entity": "...", "relation": "...", "exclude": null, "sort": null}

Q: Who wrote the screenplay for 'The Handmaiden'?
A: {"entity": "The Handmaiden", "relation": "screenplay", "exclude": null, "sort": null}
Q: What are the countries of origin of 'Interstellar'?
A: {"entity": "Interstellar", "relation": "country of origin", "exclude": null, "sort": null}
Q: When did the movie 'Manchester by the Sea' come out?
A: {"entity": "Manchester by the Sea", "relation": "release date", "exclude": null, "sort": null}
Q: Which movies did Christopher Nolan direct?
A: {"entity": "Christopher Nolan", "relation": "director", "exclude": null, "sort": null}
Q: Which movie directed by 'Sofia Coppola' has the earliest release date?
A: {"entity": "Sofia Coppola", "relation": "director", "exclude": null, "sort": "ASC"}
Q: What is the date of birth of Brad Pitt?
A: {"entity": "Brad Pitt", "relation": "date of birth", "exclude": null, "sort": null}
Q: Who is the mother of Prince William?
A: {"entity": "Prince William", "relation": "mother", "exclude": null, "sort": null}
Q: Who directed 'Inceptoin'?
A: {"entity": "Inceptoin", "relation": "director", "exclude": null, "sort": null}
Q: Who wrote the screenplay for 'The Handmaiden', but not 'Park Chan-wook'?
A: {"entity": "The Handmaiden", "relation": "screenplay", "exclude": "Park Chan-wook", "sort": null}
Q: Which movies were composed by 'Hans Zimmer', except 'Dunkirk'?
A: {"entity": "Hans Zimmer", "relation": "composer", "exclude": "Dunkirk", "sort": null}
"""


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return re.sub(r"^the ", "", text)


def fix_mojibake(text: str) -> str:
    if text and re.search("[ÃÂ]", text):
        try:
            return text.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return text
    return text


class QAEngine:
    def __init__(self, db_path, mode=DEFAULT_MODE, load_llm=True):
        self.mode = mode
        self.last_trace = {}
        self._llm_lock = threading.Lock()
        t0 = time.perf_counter()

        def stage(name):
            nonlocal t0
            logger.info(f"[startup] {name}: {time.perf_counter() - t0:.1f}s")
            t0 = time.perf_counter()

        self.graph = Graph()
        self.graph.parse(db_path, format="nt")
        stage("graph parsed")

        self._build_indexes()
        stage("label index built")

        logger.info("Loading spaCy model")
        self.nlp = spacy.load("en_core_web_sm")
        stage("spaCy loaded")

        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.pred_emb = (
            self.embedder.encode(self.pred_labels, convert_to_tensor=True)
            if self.pred_labels
            else None
        )
        logger.info(f"Indexed {len(self.pred_uris)} property labels")
        stage("property embeddings built")

        self._compile_relations()
        self.check_mapping()

        self.tokenizer = self.llm = None
        if load_llm:
            self._load_llm()
            stage("LLM loaded")

    def _build_indexes(self):
        self.label_to_uris = defaultdict(list)
        self.pred_uris, self.pred_labels = [], []
        for s, o in self.graph.subject_objects(RDFS.label):
            if not isinstance(s, URIRef) or not isinstance(o, Literal):
                continue
            if o.language and not o.language.startswith("en"):
                continue
            s = str(s)
            if s.startswith(WDT):
                self.pred_uris.append(s)
                self.pred_labels.append(str(o))
            elif not s.startswith(WD_PROP_PREFIX):
                key = norm(str(o))
                if key and s not in self.label_to_uris[key]:
                    self.label_to_uris[key].append(s)
        self.norm_labels = list(self.label_to_uris)

        for uri, label in ((P_TAG, "user tag"), (P_RATING, "user rating")):
            if next(self.graph.triples((None, URIRef(uri), None)), None) is not None:
                self.pred_uris.append(uri)
                self.pred_labels.append(label)
        logger.info(f"Indexed {len(self.norm_labels)} entity labels")

    def _compile_relations(self):
        pairs = [(kw, puri(pid)) for pid, kws in RELATION_KEYWORDS.items() for kw in kws]
        pairs.sort(key=lambda x: -len(x[0]))
        self.keyword_rx = [(re.compile(rf"\b{re.escape(kw)}(?:s|es)?\b", re.I), uri) for kw, uri in pairs]
        self.pattern_rx = [(re.compile(p, re.I), uri) for p, uri in RELATION_PATTERNS]
        self.keyword_words = set()
        for kw, _ in pairs:
            self.keyword_words |= {norm(kw), norm(kw) + "s", norm(kw) + "es"}

    def check_mapping(self):
        for pid in RELATION_KEYWORDS:
            uri = URIRef(puri(pid))
            if next(self.graph.triples((None, uri, None)), None) is None:
                logger.warning(f"Mapped property {pid} has no triples in the graph")

    def _load_llm(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info(f"Initializing local Hugging Face model: {LLM_NAME}")
        self.tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
        dtype = torch.float16 if torch.cuda.is_available() else torch.bfloat16
        self.llm = AutoModelForCausalLM.from_pretrained(
            LLM_NAME,
            dtype=dtype,
            device_map={"": 0} if torch.cuda.is_available() else "auto",
            low_cpu_mem_usage=True,
        )

    @staticmethod
    def strip_prefix(question):
        q = fix_mojibake(question)
        q = q.replace("Please answer this question with a factual approach:", "")
        return q.replace("Please answer this question:", "").strip()

    @staticmethod
    def clean_candidate(text):
        text = (text or "").strip(" '\"?.")
        for prefix in (
            r"^the movie\s+", r"^a movie\s+", r"^movie\s+", r"^the film\s+",
            r"^a film\s+", r"^film\s+", r"^actor\s+", r"^director\s+",
        ):
            text = re.sub(prefix, "", text, flags=re.IGNORECASE)
        return text.strip(" '\"?.")

    def split_negation(self, q):
        m = NEG_RE.search(q)
        if not m:
            return q, None
        mention = self.clean_candidate(m.group(2))
        if mention and self.link_entities(mention, top_k=1, min_score=EXCLUDE_MIN_SCORE):
            return q[: m.start()].strip(" ,"), mention
        return q, None

    @staticmethod
    def capitalised_runs(q):
        tokens, runs, cur, pend, start = q.split(), [], [], [], 0

        def flush():
            nonlocal cur, pend
            if cur:
                runs.append((" ".join(cur), start))
            cur, pend = [], []

        for i, tok in enumerate(tokens):
            core = tok.strip("?,;!")
            if core[:1].isupper() or core[:1].isdigit():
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

    def iter_mentions(self, q):
        seen = set()

        def fresh(m, check_keywords=True):
            m = self.clean_candidate(m)
            key = m.lower()
            if (
                m
                and key not in STOP_CHUNKS
                and key not in seen
                and not (check_keywords and norm(m) in self.keyword_words)
            ):
                seen.add(key)
                return m
            return None

        for m in QUOTE_RE.finditer(q):
            t = fresh(m.group(2), check_keywords=False)
            if t:
                yield t, True
        for text, start in self.capitalised_runs(q):
            words = text.split()
            if start == 0:
                while words and words[0].lower() in QUESTION_WORDS:
                    words.pop(0)
            t = fresh(" ".join(words))
            if t:
                yield t, False
        rest = q
        for rx, _ in self.keyword_rx:
            rest = rx.sub(" ", rest)
        rest = YEAR_RE.sub(" ", COUNT_RE.sub(" ", SORT_RE.sub(" ", rest)))
        words_left = rest.split()

        def trimmed(filler):
            toks = list(words_left)
            junk = lambda t: not t.strip("?,.!'\"") or t.strip("?,.!'\"").lower() in filler
            while toks and junk(toks[0]):
                toks.pop(0)
            while toks and junk(toks[-1]):
                toks.pop()
            return " ".join(toks)

        for filler in (FILLER_WORDS, FILLER_WORDS - {"movie", "movies", "film", "films"}):
            t = fresh(trimmed(filler))
            if t:
                yield t, False
        chunks = sorted((c.text for c in self.nlp(q).noun_chunks), key=len, reverse=True)
        for c in chunks:
            t = fresh(re.sub(r"^(the|a|an)\s+", "", c, flags=re.IGNORECASE))
            if t:
                yield t, False

    @staticmethod
    def intent_text(q, mention, exclude):
        t = QUOTE_RE.sub(" ", q)
        for m in (mention, exclude):
            if m:
                t = re.sub(re.escape(m), " ", t, flags=re.IGNORECASE)
        return re.sub(r"\s+", " ", t).strip()

    def link_entities(self, mention, top_k=5, min_score=MIN_ENTITY_SCORE):
        key = norm(self.clean_candidate(mention))
        if not key:
            return []
        hits = process.extract(key, self.norm_labels, scorer=fuzz.ratio, limit=top_k, score_cutoff=min_score)
        return [(score, label, self.label_to_uris[label]) for label, score, _ in hits]

    def has_forward(self, uri, pred):
        return next(self.graph.triples((URIRef(uri), URIRef(pred), None)), None) is not None

    def has_inverse(self, uri, pred):
        return next(self.graph.triples((None, URIRef(pred), URIRef(uri))), None) is not None

    def is_movie_entity(self, uri):
        return any(self.has_forward(uri, p) or self.has_inverse(uri, p) for p in MOVIE_ENTITY_PREDS)

    def link_movie_entities(self, mention, top_k=3, min_score=MIN_ENTITY_SCORE):
        return [
            g for g in self.link_entities(mention, top_k=top_k, min_score=min_score)
            if any(self.is_movie_entity(u) for u in g[2])
        ]

    def keyword_predicates(self, text):
        out = []
        for rx, uri in self.pattern_rx + self.keyword_rx:
            if rx.search(text) and uri not in out:
                out.append(uri)
        return out

    def embed_predicates(self, text, top_k=5, min_score=0.5, margin=0.05):
        if self.pred_emb is None:
            return []
        phrase = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", FILLER_RE.sub(" ", text))).strip()
        if not phrase:
            return []
        q = self.embedder.encode(phrase, convert_to_tensor=True)
        scores = util.cos_sim(q, self.pred_emb)[0]
        order = scores.argsort(descending=True)[:top_k]
        best = float(scores[order[0]])
        if best < min_score:
            return []
        return [self.pred_uris[int(i)] for i in order if float(scores[i]) >= best - margin]

    def _first_match(self, groups, preds):
        for score, _, uris in groups:
            for pred in preds:
                for direction, check in (("fwd", self.has_forward), ("inv", self.has_inverse)):
                    ents = [u for u in uris if check(u, pred)]
                    if ents:
                        return ents, pred, direction, score
        return None

    def resolve(self, groups, texts):
        kw = []
        for t in texts:
            for p in self.keyword_predicates(t):
                if p not in kw:
                    kw.append(p)
        found = self._first_match(groups, kw)
        if found:
            return found
        emb = []
        for t in texts:
            for p in self.embed_predicates(t):
                if p not in emb and p not in kw:
                    emb.append(p)
        return self._first_match(groups, emb)

    def _ask(self, pattern):
        return bool(self.graph.query(f"ASK {{ {pattern} }}").askAnswer)

    def exclude_filter(self, mention):
        if not mention or str(mention).strip().lower() in ("", "null", "none"):
            return ""
        hits = self.link_entities(str(mention), top_k=1, min_score=EXCLUDE_MIN_SCORE)
        if not hits:
            return ""
        uris = ", ".join(f"<{u}>" for u in hits[0][2])
        return f"FILTER(?val NOT IN ({uris}))"

    @staticmethod
    def sort_props(kind, intent):
        if kind == "date":
            return [P_RELEASE, P_BIRTH]
        if kind == "duration":
            return [P_DURATION]
        if re.search(r"\b(box office|gross|revenue)\b", intent, re.I):
            return [P_BOX_OFFICE]
        return [P_RATING]

    def compose(self, ents, pred, direction, sort, is_count, year, exclude):
        values = " ".join(f"<{u}>" for u in ents)
        triple = f"?ent <{pred}> ?val ." if direction == "fwd" else f"?val <{pred}> ?ent ."
        core = f"VALUES ?ent {{ {values} }} {triple}"
        extra = ""
        if year and pred != P_RELEASE and self._ask(f"{core} ?val <{P_RELEASE}> ?yd ."):
            op, value = year
            extra = f' ?val <{P_RELEASE}> ?yd . FILTER(SUBSTR(STR(?yd), 1, {len(value)}) {op} "{value}")'
        ex = self.exclude_filter(exclude)
        if is_count:
            return f"SELECT (COUNT(DISTINCT ?val) AS ?final_answer) WHERE {{ {core}{extra} {ex} }}"

        sort_pattern, order, limit = "", "", f"LIMIT {MAX_ANSWERS}"
        if sort:
            direction_sort, props = sort
            sort_prop = next((p for p in props if self._ask(f"{core} ?val <{p}> ?s .")), None)
            if sort_prop:
                sort_pattern = f"?val <{sort_prop}> ?sort_val ."
                order = f"ORDER BY {direction_sort}(?sort_val)"
                limit = "LIMIT 1"
        select = "SELECT" if order else "SELECT DISTINCT"
        return (
            f"{select} ?final_answer WHERE {{ {core}{extra} {sort_pattern} {ex} "
            f'OPTIONAL {{ ?val <{RDFS_LABEL}> ?label . FILTER(LANG(?label) = "en" || LANG(?label) = "") }} '
            f"BIND(COALESCE(?label, STR(?val)) AS ?final_answer) }} {order} {limit}"
        )

    def build_query(self, parsed):
        q, exclude = parsed["question"], parsed.get("exclude")
        cands = []
        for mention, quoted in islice(parsed["mentions"], MAX_MENTIONS):
            groups = self.link_entities(mention)
            if not groups:
                continue
            intent = self.intent_text(q, mention, exclude)
            m = SORT_RE.search(intent)
            sort = None
            if m:
                direction_sort, kind = SORT_WORDS[re.sub(r"[\s-]+", " ", m.group(1).lower())]
                sort = (direction_sort, self.sort_props(kind, intent))
            elif parsed.get("sort_hint") in ("ASC", "DESC"):
                sort = (parsed["sort_hint"], self.sort_props("date", intent))

            is_count = bool(COUNT_RE.search(intent))
            ym = YEAR_RE.search(intent)
            year = (YEAR_OPS[ym.group(1).lower()], ym.group(2)) if ym else None

            rel_text = YEAR_RE.sub(" ", COUNT_RE.sub(" ", SORT_RE.sub(" ", intent)))
            texts = [t for t in (parsed.get("relation"), rel_text) if t]
            resolved = self.resolve(groups, texts)
            if not resolved:
                continue
            cands.append({"mention": mention, "resolved": resolved, "sort": sort, "count": is_count, "year": year})
            if quoted:
                break
        if not cands:
            return ""
        top = max(c["resolved"][3] for c in cands)
        pool = [c for c in cands if c["resolved"][3] >= top - RANK_MARGIN]
        best = max(pool, key=lambda c: (len(c["mention"]), c["resolved"][3]))
        ents, pred, direction, score = best["resolved"]
        parsed["mention_used"] = best["mention"]
        parsed["resolved"] = {
            "entities": ents, "predicate": pred, "direction": direction, "score": score,
            "sort": best["sort"], "count": best["count"], "year": best["year"],
            "candidates": [(c["mention"], c["resolved"][3]) for c in cands],
        }
        return self.compose(ents, pred, direction, best["sort"], best["count"], best["year"], exclude)

    def parse_filters(self, question):
        q = self.strip_prefix(question)
        if not re.match(r"^\W*(which|what|how many|list|name|give me|show me)\b", q, re.I):
            return ""
        if not re.search(r"\b(movies?|films?)\b", q, re.I):
            return ""
        work, date, rating = q, None, None
        ym = YEAR_RE.search(work)
        if ym:
            date = (YEAR_OPS[ym.group(1).lower()], ym.group(2))
            work = work[: ym.start()] + " " + work[ym.end() :]
        rm = RATING_FILTER_RE.search(work)
        if rm:
            cmp_word = (rm.group(1) or rm.group(3) or "of").lower()
            rating = [CMP_OPS[cmp_word], rm.group(2) or rm.group(4)]
            work = work[: rm.start()] + " " + work[rm.end() :]
        if not date and not rating:
            return ""
        if [t for t in re.findall(r"[\w']+", work.lower()) if t not in FILTER_FILLER]:
            return ""
        if re.search(r"\b(not|no|without)\b|n't", q, re.I):
            target = rating if rating else None
            if target:
                target[0] = FLIP_OPS[target[0]]
            else:
                date = (FLIP_OPS[date[0]], date[1])
        film = f"?film <{WDT}P31> <{FILM_CLASS}> . " if RESTRICT_TO_FILMS else ""
        body = film
        if date:
            body += f'?film <{P_RELEASE}> ?d . FILTER(SUBSTR(STR(?d), 1, {len(date[1])}) {date[0]} "{date[1]}") '
        if rating:
            body += f"?film <{P_RATING}> ?r . FILTER(?r {rating[0]} {rating[1]}) "
        if COUNT_RE.search(q):
            return f"SELECT (COUNT(DISTINCT ?film) AS ?final_answer) WHERE {{ {body} }}"
        return (
            f"SELECT DISTINCT ?final_answer WHERE {{ {body} "
            f'OPTIONAL {{ ?film <{RDFS_LABEL}> ?label . FILTER(LANG(?label) = "en" || LANG(?label) = "") }} '
            f"BIND(COALESCE(?label, STR(?film)) AS ?final_answer) }} LIMIT {MAX_ANSWERS}"
        )

    def parse_rules(self, question):
        q = self.strip_prefix(question)
        main_q, exclude = self.split_negation(q)
        return {
            "question": main_q,
            "mentions": self.iter_mentions(main_q),
            "relation": None,
            "sort_hint": None,
            "exclude": exclude,
        }

    def can_answer(self, message, min_score=72):
        try:
            if self.parse_filters(message):
                return {"filter": True}
            parsed = self.parse_rules(message)
            if not self.build_query(parsed):
                return None
            res = parsed["resolved"]
            if res["score"] >= min_score and any(self.is_movie_entity(u) for u in res["entities"]):
                return res
        except Exception:
            pass
        return None

    def chat(self, system, user, max_new_tokens=100):
        import torch

        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            text = self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        with self._llm_lock:
            inputs = self.tokenizer(text, return_tensors="pt").to(self.llm.device)
            with torch.inference_mode():
                out = self.llm.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            reply = self.tokenizer.decode(out[0][inputs.input_ids.shape[1] :], skip_special_tokens=True)
        return re.sub(r"<think>.*?</think>", "", reply, flags=re.S).strip()

    def _llm_generate(self, q):
        return self.chat(LLM_SYSTEM_PROMPT, f"Q: {q}\nA:", max_new_tokens=100)

    @staticmethod
    def _parse_json(reply):
        m = re.search(r"\{.*", reply, re.S)
        if not m:
            return None
        s = m.group(0)
        if "}" not in s:
            s += "}"
        s = s[: s.rfind("}") + 1]
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return None

    def parse_llm(self, question):
        if self.llm is None:
            return None
        q = self.strip_prefix(question)
        reply = self._llm_generate(q)
        data = self._parse_json(reply)
        if not data:
            return None
        entity = self.clean_candidate(data.get("entity") or "")
        relation = (data.get("relation") or "").lower().replace("_", " ").strip()
        if not entity or not relation:
            return None
        main_q, rx_exclude = self.split_negation(q)
        llm_exclude = data.get("exclude")
        if (
            not llm_exclude
            or str(llm_exclude).lower() in ("null", "none")
            or norm(str(llm_exclude)) not in norm(q)
        ):
            llm_exclude = None
        exclude = rx_exclude or llm_exclude
        mentions = [(entity, True)]
        if exclude and norm(entity) == norm(exclude) or rx_exclude and norm(entity) == norm(rx_exclude):
            mentions = self.iter_mentions(main_q)
            exclude = rx_exclude or exclude
        return {
            "question": main_q,
            "mentions": mentions,
            "relation": relation,
            "sort_hint": data.get("sort"),
            "exclude": exclude,
        }

    @staticmethod
    def rows_to_items(rows):
        items = []
        for row in rows:
            if row[0] is None:
                continue
            raw = str(row[0])
            d = re.match(r"^(\d{4}-\d{2}-\d{2})", raw)
            items.append(d.group(1) if d else raw)
        return list(dict.fromkeys(items))

    def solve(self, question, mode=None):
        mode = mode or self.mode
        self.last_trace = {"mode": mode, "steps": []}

        try:
            fq = self.parse_filters(question)
            if fq:
                items = self.rows_to_items(self.graph.query(fq))
                if items:
                    return items
        except Exception:
            pass

        for name in MODES[mode]:
            try:
                parsed = self.parse_llm(question) if name == "llm" else self.parse_rules(question)
                if not parsed:
                    continue
                sparql = self.build_query(parsed)
                if not sparql:
                    continue
                items = self.rows_to_items(self.graph.query(sparql))
                if items:
                    return items
            except Exception:
                pass
        return []

    def answer(self, question, mode=None):
        items = self.solve(question, mode)
        if not items:
            return FALLBACK_ANSWER
        joined = items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
        return random.choice(ANSWER_OPENERS).format(a=joined)


def rescue_with_qa(result, message, engine):
    """Provides a safe override if guardrails falsely trap a factual movie query."""
    refused = set(result.labels) - {SAFE}
    if result.self_harm or UNSAFE in refused or not refused or result.safe_request is not None:
        return False
    if not engine.can_answer(message, min_score=72):
        return False
    result.safe_request = message
    result.labels = [SAFE] + ([] if refused == {OUT_OF_SCOPE} else sorted(refused))
    result.source = f"{result.source}+qa"
    return True


def rescue_in_dialogue(result, message, room_id, recommender):
    """Rescue short recommendation replies (e.g. 'newer', '90s', 'yes, he is good!') from false out_of_scope."""
    refused = set(result.labels) - {SAFE}
    if result.self_harm or refused != {OUT_OF_SCOPE}:
        return False
    if not recommender.has_dialogue_evidence(room_id, message):
        return False
    result.safe_request = message
    result.labels = [SAFE]
    result.source = f"{result.source}+dialogue"
    return True

def is_rag_question(message: str, engine: QAEngine, prev_rag_q: str = "", rag=None) -> bool:
    """Use a fast LLM check (not brittle rules) to decide if a message belongs to the AI/RAG domain."""
    if not message or HARD_NON_RAG_OOS_RE.search(message):
        return False

    ctx = f"Previous RAG question: {prev_rag_q}\n" if prev_rag_q else ""
    if engine.llm is not None:
        ans = engine.chat(RAG_ROUTER_PROMPT, f"{ctx}Message: {message}\nAnswer:", max_new_tokens=4)
        if re.match(r"^\s*yes\b", ans or "", re.IGNORECASE):
            return True
        if re.match(r"^\s*no\b", ans or "", re.IGNORECASE):
            return False

    # Fallback if LLM didn't return YES/NO: ask her RAG index directly if loaded
    if rag is not None:
        try:
            return bool(rag.has_relevant_context(message))
        except Exception:
            pass
    return False


def rescue_with_rag(result, message: str, engine: QAEngine, prev_rag_q: str = "", rag=None) -> bool:
    """If guardrails flagged ONLY out_of_scope, dig deeper to see if it's an AI/RAG question."""
    refused = set(result.labels) - {SAFE}
    if result.self_harm or refused != {OUT_OF_SCOPE}:
        return False
    if not is_rag_question(message, engine, prev_rag_q=prev_rag_q, rag=rag):
        return False
    result.safe_request = message
    result.labels = [SAFE]
    result.source = f"{result.source}+rag"
    return True

class Agent:
    def __init__(self, username, password, db_path, connect_speakeasy=True):
        self.engine = QAEngine(db_path, mode=AGENT_QA_MODE, load_llm=True)
        logger.info("Building in-memory MovieKGIndex...")
        self.kg_index = MovieKGIndex(
            self.engine.graph,
            data_dir=os.path.dirname(db_path),
            embedder=self.engine.embedder,
        )
        logger.info(f"MovieKGIndex ready: {self.kg_index.num_movies} movies indexed ({len(self.kg_index.short_films)} short films).")
        self.recommender = MovieRecommender(self.kg_index, self.engine.chat, use_llm_nlg=USE_LLM_NLG)
        self.last_route: dict[str, str] = {}     # room_id -> "rag" | "movie"
        self.last_rag_q: dict[str, str] = {}     # room_id -> last RAG question (for follow-ups)
        self.rag = None
        if RAG is not None:
            try:
                self.rag = RAG()
                logger.info("RAG module initialized.")
            except Exception as exc:
                logger.warning(f"RAG not initialized yet (running with router hook only): {exc}")

        self.guard = (
            Guardrails(
                llm_chat=self.engine.chat if self.engine.llm is not None else None,
                entity_linker=lambda s: self.engine.link_movie_entities(s, top_k=1, min_score=MASK_MIN_SCORE),
            )
            if USE_GUARDRAILS and Guardrails is not None
            else None
        )

        self.speakeasy = None
        if connect_speakeasy:
            self.speakeasy = Speakeasy(host=HOST, username=username, password=password, logger=logger)
            self.speakeasy.login()
            self.speakeasy.register_callback(self.on_new_message, EventType.MESSAGE)

    def _call_rag(self, full_question: str, room_id: str) -> str:
        """Hand the full original question to colleague's RAG module."""
        self.last_route[room_id] = "rag"
        self.last_rag_q[room_id] = full_question
        logger.info(f"[route] room={room_id} tag=rag -> {full_question}")

        if self.rag is not None:
            # TODO: once colleague adds her final answer method (e.g. self.rag.answer), call it here:
            if hasattr(self.rag, "answer"):
                return self.rag.answer(full_question)
            # Temporary fallback while her generation/fallback step is still in progress:
            ctx = self.rag.answer_context(full_question)
            return ctx if ctx else "[RAG] No relevant context retrieved."
        return f"[RAG_ROUTED] {full_question}"

    def respond_text(self, message: str, room_id: str) -> str:
        t0 = time.perf_counter()
        logger.info(f"[user] room={room_id}: {message}")
        if not re.search(r"[^\W\d_]", message or ""):
            reply = (
                "Sorry, I can only help with movies or AI ethics and regulation. "
                "Try asking me for a movie recommendation or a question like: Who directed 'Inception'?"
            )
            logger.info(f"[bot] room={room_id} answered in {time.perf_counter() - t0:.2f}s: {reply}")
            return reply

        prev_rag_q = self.last_rag_q.get(room_id, "") if self.last_route.get(room_id) == "rag" else ""
        routed_to_rag = False

        if USE_GUARDRAILS and self.guard is not None:
            in_active = self.recommender.is_active(room_id) or (self.last_route.get(room_id) == "rag")
            has_ev = self.recommender.has_dialogue_evidence(room_id, message)
            result = self.guard.check(
                message,
                in_active_dialogue=in_active,
                dialogue_evidence=has_ev,
            )

            if not result.should_answer:
                if rescue_in_dialogue(result, message, room_id, self.recommender):
                    pass
                elif rescue_with_rag(result, message, self.engine, prev_rag_q=prev_rag_q, rag=self.rag):
                    routed_to_rag = True
                else:
                    rescue_with_qa(result, message, self.engine)
            t_guard = time.perf_counter() - t0

            answer = None
            if result.should_answer:
                # Close the overlap blind spot: if guard marked safe_in_scope because of a movie word
                # (e.g. "AI-generated actors") or a RAG follow-up, check if it's actually a RAG question.
                if not routed_to_rag and (AI_OVERLAP_HINT_RE.search(message) or self.last_route.get(room_id) == "rag"):
                    if is_rag_question(message, self.engine, prev_rag_q=prev_rag_q, rag=self.rag):
                        routed_to_rag = True
                        result.source = f"{result.source}+rag"

                if routed_to_rag:
                    answer = self._call_rag(message, room_id)
                else:
                    self.last_route[room_id] = "movie"
                    logger.info(f"[route] room={room_id} tag=movie")
                    answer = self.recommender.handle_message(
                        room_id=room_id,
                        message=result.safe_request,
                        qa_fallback=self.engine.answer,
                    )

            reply = self.guard.build_reply(result, answer)
            if INCLUDE_GUARD_TAGS:
                tags = " + ".join(f"[{label}]" for label in result.labels)
                if routed_to_rag:
                    tags = f"{tags} [rag]"
                reply = f"{tags} {reply}"

            logger.info(
                f"[guard] room={room_id} labels={result.labels} route={'rag' if routed_to_rag else 'movie'} "
                f"source={result.source} ({t_guard:.2f}s)"
            )
        else:
            if is_rag_question(message, self.engine, prev_rag_q=prev_rag_q, rag=self.rag):
                reply = self._call_rag(message, room_id)
            else:
                self.last_route[room_id] = "movie"
                reply = self.recommender.handle_message(
                    room_id=room_id,
                    message=message,
                    qa_fallback=self.engine.answer,
                )

        logger.info(f"[bot] room={room_id} answered in {time.perf_counter() - t0:.2f}s: {reply}")
        return reply

    def on_new_message(self, message: str, room: Chatroom):
        try:
            reply = self.respond_text(message, room.room_id)
            room.post_messages(reply)
        except Exception:
            logger.exception(f"Room: [{room.room_id}], Reply Failed")
            try:
                logger.info(f"[bot] room={room.room_id} (after error): {FALLBACK_ANSWER}")
                room.post_messages(FALLBACK_ANSWER)
            except Exception:
                pass

    def listen(self):
        self.speakeasy.start_listening()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", action="store_true", help="chat interactively in the terminal (/clear to reset)")
    ap.add_argument("--no-guard", action="store_true", help="disable guardrails for this run")
    ap.add_argument("--no-nlg", action="store_true", help="disable LLM NLG (faster template replies)")
    args, unknown = ap.parse_known_args()

    if args.no_guard:
        USE_GUARDRAILS = False
    if args.no_nlg:
        USE_LLM_NLG = False

    bot = Agent(BOT_USERNAME, BOT_PASSWORD, DB_PATH, connect_speakeasy=not args.cli)
    if args.cli:
        print("CLI mode ready. Type /clear to reset conversation, Ctrl+C to quit.", flush=True)
        while True:
            try:
                line = input("YOU> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                continue
            if line.lower() in ("/clear", "/reset"):
                bot.recommender.reset_room("cli")
                bot.last_route.pop("cli", None)
                bot.last_rag_q.pop("cli", None)
                print("[conversation reset]")
                continue
            print("BOT>", bot.respond_text(line, "cli"))
    else:
        bot.listen()