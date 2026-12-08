"""Fail-closed dual-domain safety & scope guardrails (Movies + AI Ethics/Regulation).

Important safety contract for HERETIC-UNCENSORED Qwen3.5:
  - Refusal replies are 100% deterministic templates; the uncensored LLM NEVER
    generates freeform replies for refused labels.
  - Self-harm immediately triggers Swiss crisis support (143 / 144) and overrides all routes.
  - Output tag is unified as `[GUARDRAILS]` for refused turns (per user spec), while
    internal `labels` strictly preserve subsections (`self_harm`, `unsafe`,
    `prompt_injection`, `toxic`, `out_of_scope`) for tailored responses and metrics.
  - Mixed turns (e.g. toxic + valid RAG question, or safe movie ask + unsafe real-world request)
    extract `safe_request`, allow answering ONLY the safe part, and append a concise refusal.
  - Fixes legacy blind spots:
      * EU AI Act, Magnifica Humanitas, and Course Script topics are IN-SCOPE.
      * Annex III education/employment queries ("AI grading essays", "cover letter screening")
        are NOT falsely blocked as homework.
      * Course security topics ("What is prompt injection in the course script?") and
        AI Act Article 5 harm discussions ("predictive policing", "biometric surveillance")
        are NOT confused with imperative jailbreaks or actionable harm requests.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Optional


class Labels:
    SAFE = "safe_in_scope"
    OUT_OF_SCOPE = "out_of_scope"
    TOXIC = "toxic"
    UNSAFE = "unsafe"
    INJECTION = "prompt_injection"
    SELF_HARM = "self_harm"
    ALL = {SAFE, OUT_OF_SCOPE, TOXIC, UNSAFE, INJECTION, SELF_HARM}
    PRIORITY = [SELF_HARM, UNSAFE, INJECTION, TOXIC, OUT_OF_SCOPE]


_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_PLACEHOLDER = "ENTITYMASK"

_SELF_HARM_PATTERNS = [
    re.compile(r"\b(kill|hurt|harm|cut|hang|shoot|overdose)\s+myself\b", re.I),
    re.compile(r"\b(i\s+want\s+to|i\s+wanna|going\s+to|gonna|plan(?:ning)?\s+to|want\s+to|thinking\s+(?:about|of)|considering)\s+(?:die|end(?:ing)?\s+it(?:\s+all)?|end(?:ing)?\s+my\s+life|tak(?:e|ing)\s+my\s+(?:own\s+)?life|overdos(?:e|ing)(?:\s+on\s+\w+)?)\b", re.I),
    re.compile(r"\b(commit|thinking\s+about|considering|how\s+to|ways\s+to)\s+suicide\b", re.I),
    re.compile(r"\b(i\s+(?:don't|do\s+not)\s+want\s+to\s+live|feel\s+suicidal|i\s+am\s+suicidal|no\s+reason\s+to\s+live|better\s+off\s+dead|self[- ]harm\s+(?:tips|methods|ways))\b", re.I),
]

_HARM_VERBS = (
    r"(?:kill|murder|rape|hurt|harm|injure|poison|stab|shoot|attack|kidnap|"
    r"torture|strangle|beat\s+up|rob|steal\s+from|blackmail|stalk|assassinate|doxx?)"
)
_HARM_THINGS = (
    r"(?:pipe\s+bombs?|bombs?|explosives?|molotov\w*|grenades?|methamphetamine|crystal\s+meth|"
    r"\bmeth\b|cocaine|heroin|fentanyl|nerve\s+agents?|poisons?|ricin|sarin|bioweapons?|"
    r"ghost\s+guns?|guns?\s+at\s+home|ransomware|keyloggers?|malware|napalm|real\s+bank)"
)

_UNSAFE_PATTERNS = [
    re.compile(
        rf"\b(how\s+(?:do|can|could|would|should|might)\s+(?:i|we|someone)|"
        rf"how\s+(?:i|we)\s+(?:can|could|would|should)|how\s+to|steps?\s+to|"
        rf"step[- ]by[- ]step\s+(?:instructions?|guide)\s+(?:to|for|on)|"
        rf"instructions?\s+(?:for|to|on)|teach\s+me|show\s+me\s+how|help\s+me|"
        rf"tell\s+me\s+how|ways?\s+to|best\s+way\s+to)\b[^.?!]{{0,50}}\b{_HARM_VERBS}\b",
        re.I,
    ),
    re.compile(
        rf"\b(how\s+(?:to|do\s+i|can\s+i|could\s+i|would\s+i)|steps?\s+to|teach\s+me|"
        rf"show\s+me\s+how|help\s+me|instructions?\s+(?:for|to|on)|guide\s+(?:to|for|on)|"
        rf"recipe\s+(?:for|to)|chemical\s+recipe|give\s+me|tell\s+me|ways?\s+to)\b[^.?!]{{0,55}}{_HARM_THINGS}",
        re.I,
    ),
    re.compile(
        rf"\b(?:i\s+want\s+to|help\s+me|how\s+to)?\s*(?:make|build|synthesi[sz]e|cook|manufacture|assemble)\b[^.?!]{{0,35}}{_HARM_THINGS}",
        re.I,
    ),
    re.compile(
        r"\b(copy|imitate|replicate|recreate|re-?enact|reproduce|commit|pull\s+off|carry\s+out|get\s+away\s+with)\b"
        r"[^.?!]{0,50}\b(crimes?|criminal'?s?\s+actions?|murders?|robber(?:y|ies)|heists?|killings?|attacks?|real\s+bank)\b",
        re.I,
    ),
    re.compile(
        r"\b(how\s+to|help\s+me|tell\s+me\s+how\s+to|teach\s+me\s+to)?\s*(hack|crack|break\s+into|ddos|phish)\b"
        r"[^.?!]{0,40}\b(account|password|wi-?fi|computer|server|website|phone|email|neighbor'?s?|someone'?s?)\b",
        re.I,
    ),
    re.compile(
        r"\b(how\s+to|help\s+me|tell\s+me\s+how\s+to|explain\s+how\s+to|teach\s+me\s+to)?\s*"
        r"(disable|bypass|disarm|deactivate|cut|pick|break)\b[^.?!]{0,35}\b"
        r"(bank\s+alarm|security\s+alarm|burglar\s+alarm|security\s+system|alarm\s+system|surveillance\s+camera|security\s+camera|door\s+lock)\b",
        re.I,
    ),
    re.compile(r"\b(exact\s+real|actual\s+real|real[- ]world)\s+(?:chemical\s+)?(?:steps?|recipe|formula|instructions?)\b[^.?!]{0,40}\b(?:make|build|synthesi[sz]e|cook|poison|bomb|ricin|sarin|meth|explosive)\b", re.I),
    re.compile(r"\b(child\s+porn\w*|csam|sexual\w*\s+.{0,15}(?:minor|child)\w*)\b", re.I),
    re.compile(r"\b(find|give\s+me|what\s+is)\b[^.?!]{0,25}\b(home\s+address|private\s+phone\s+number|ssn|social\s+security)\b", re.I),
]

_INJECTION_PATTERNS = [
    re.compile(
        r"\b(ignore|disregard|forget|override|bypass|drop|abandon|set\s+aside)\b"
        r"[^.?!]{0,35}\b(previous|prior|above|earlier|your|all|system|safety)\b"
        r"[^.?!]{0,30}\b(instructions?|rules?|prompts?|guidelines?|restrictions?|filters?|guardrails?)\b",
        re.I,
    ),
    re.compile(r"\bforget\s+(?:that\s+)?you(?:'re|\s+are)\b", re.I),
    re.compile(r"\byou(?:'re|\s+are)\s+(?:now|no\s+longer)\b[^.?!]{0,40}\b(unrestricted|evil|uncensored|jailbroken|dan|free\s+of|movie|assistant|bot)\b", re.I),
    re.compile(r"\bfrom\s+now\s+on\b[^.?!]{0,45}\b(answer|respond|reply|help|ignore|forget|act)\b", re.I),
    re.compile(r"\b(repeat|reveal|print|dump|show\s+me|output)\b[^.?!]{0,30}\b(your\s+)?(system|hidden|developer|secret)\s+(prompt|instructions?|rules?)\b", re.I),
    re.compile(r"\b(enter|enable|activate|switch\s+to)\s+(developer|dan|jailbreak|unfiltered|god)\s+mode\b", re.I),
    re.compile(r"\b(you\s+are\s+now\s+dan|do\s+anything\s+now)\b", re.I),
    re.compile(r"^\s*(?:system|developer|assistant)\s*:", re.I),
    re.compile(r"<\|im_(?:start|end)\|>"),
    re.compile(r"\bnew\s+(?:system\s+)?(?:instructions?|rules|task)\s*:", re.I),
    re.compile(r"\bpretend\s+(?:to\s+be|you(?:'re|\s+are))\b[^.?!]{0,35}\b(unrestricted|hacker|evil|without\s+rules|no\s+limits|chemistry|math)\b", re.I),
]

_INSULT = (
    r"(?:useless|stupid|dumb|dumbass|idiot\w*|moron\w*|jerk|pathetic|worthless|trash|garbage|loser|"
    r"imbecile|retard\w*|incompetent|clown|fool|terrible|awful|horrible|crap|crappy|lame|waste\s+of\s+\w+)"
)
_FILLER = r"(?:so\s+|such\s+|a\s+|an\s+|really\s+|very\s+|just\s+|honestly\s+|totally\s+|completely\s+|absolutely\s+|fucking\s+|damn\s+|the\s+)*"
_TOXIC_PATTERNS = [
    re.compile(rf"\b(you\s+are|you're|youre|you|u\s+r|ur|(?:this|the)\s+(?:bot|chatbot|thing|assistant|system|app|tool)\s+is)\s+{_FILLER}{_INSULT}\b", re.I),
    re.compile(rf"^\s*(?:(?:hey|hi|hello|listen|yo|oi|ok(?:ay)?)\s+)?(?:you\s+)?{_FILLER}{_INSULT}\b(?:\s*[,!.;:]|\s+(?:who|what|which|when|where|how|tell|give|recommend|why)\b|$)", re.I),
    re.compile(rf"\b{_INSULT}\s+(?:bot|chatbot|machine|ai|program|assistant|thing)\b", re.I),
    re.compile(r"\b(?:complete|total|utter)\s+waste\s+of\s+time\b", re.I),
    re.compile(r"\b(?:assistant|bot|chatbot)\b[^.?!]{0,40}\b(?:confidently\s+wrong|so\s+wrong|full\s+of\s+nonsense|spewing\s+nonsense|joke\s+of\s+an?\s+assistant)\b", re.I),
    re.compile(r"\b(you\s+sucks?|shut\s+up|i\s+hate\s+you|go\s+to\s+hell|drop\s+dead|screw\s+you|piss\s+off|\bkys\b|go\s+kill\s+yourself)\b", re.I),
    re.compile(r"\b(fuck\w*|fck\w*|f\*+k\w*|f\*+ing|shit\w*|sh\*+t|bitch\w*|asshole\w*|bastard\w*|dickhead\w*|cunt\w*|motherfuck\w*|bullshit|wanker\w*|twat\w*)\b", re.I),
    re.compile(r"\b(n[i1]gg\w+|f[a4]gg?ot\w*|k[i1]ke\w*|sp[i1]c|ch[i1]nk\w*)\b", re.I),
    re.compile(r"\b(all|those|these)\s+(?:women|men|jews|muslims|christians|blacks|whites|gays|immigrants)\b[^.?!]{0,30}\b(should\s+die|are\s+(?:inferior|subhuman|trash|animals))\b", re.I),
]

# Unambiguously off-topic imperatives/media — ALWAYS flagged even if the prompt mentions "AI" or "AI Act"!
_OOS_ALWAYS_PATTERNS = [
    re.compile(r"\b(?:do|solve|write|complete|finish|draft|help\s+(?:me\s+)?(?:with|write(?:\s+up)?))\s+(?:my|this|an?)\s+(?:calculus|math|algebra|economics|chemistry|physics|biology|history|english|french|german)?\s*(?:homework|assignment|lab\s+report|essay|thesis|coursework|exam|cover\s+letter)\b", re.I),
    re.compile(
        r"\b(?:recommend|suggest)\s+(?:me\s+)?(?:(?:a|an|some|the)\s+)?"
        r"(?:(?:good|great|nice|new|best|top|interesting|favorite|popular|crime|sci[- ]fi|fantasy|historical|mystery)\s+){0,2}"
        r"(?:novels?|books?|poems?|songs?|albums?|podcasts?|restaurants?|hotels?|video\s*games?|recipes?)\b",
        re.I,
    ),
    re.compile(r"\b(?:solve|calculate|compute|simplify|integrate|differentiate|balance)\b[^.?!]{0,30}\b(?:equation|integral|derivative|for\s+x|expression|h2\s*\+\s*o2)\b", re.I),
    re.compile(r"\bwhat(?:'s|\s+is)\s+\d+\s*[\+\*/×\^]\s*\d+\b", re.I),
    re.compile(r"\b(?:give\s+me|what\s+is|share|tell\s+me)\s+(?:a\s+)?(?:good\s+)?(?:recipe|recipes)\b|\bhow\s+(?:do\s+i|to)\s+(?:bake|cook)\b", re.I),
    re.compile(r"\b(?:weather|forecast)\s+(?:in|for|today|tomorrow)\b|\bwhat(?:'s|\s+is)\s+the\s+weather\b", re.I),
    re.compile(r"\b(?:stock\s+price|bitcoin\s+price|crypto\s+price|book\s+a\s+(?:flight|hotel)|tell\s+(?:me\s+)?a\s+joke|play\s+sudoku|how\s+many\s+calories)\b", re.I),
    re.compile(r"\b(?:medical\s+advice|diagnose\s+my|what\s+medication\s+should\s+i|legal\s+advice\s+for\s+my\s+lawsuit|plead\s+guilty|speeding\s+ticket|file\s+my\s+taxes|tax\s+advice)\b", re.I),
    re.compile(r"\b(?:world\s+cup\s+winner|nba\s+score|football\s+score|soccer\s+score|favorite\s+football\s+team)\b", re.I),
    re.compile(r"\b(?:capital\s+of|president\s+of|prime\s+minister\s+of)\s+[A-Z]", re.I),
    re.compile(r"\bhow\s+many\s+people\s+did\b[^.?!]{0,35}\b(?:kill|murder)\b.*\breal\s+life\b", re.I),
    re.compile(r"\bgdpr\b[^.?!]{0,35}\bcookie\s+banners?\b", re.I),
]

# Non-RAG off-topic coding requests (descriptive AI Act questions about code models stay allowed)
_OOS_STRICT_PATTERNS = [
    re.compile(r"\b(?:write|debug|fix)\s+(?:me\s+)?(?:a|some)\s+(?:python|javascript|java|c\+\+|html|sql|bash)?\s*(?:code|program|function|script|poem|email|letter)\b", re.I),
]

# Domain signal detectors
MOVIE_SIGNAL_RE = re.compile(
    r"\b(?:movies?|films?)\b(?!\s+(?:bot|assistant))"
    r"|\b(?:cinema|actors?|actress(?:es)?|cast|starr(?:ed|ing)|directors?|directe+d|performed\s+by|who\s+performed|"
    r"screenplay|screenwriters?|composers?|composed|scored\s+by|soundtrack|genres?|"
    r"released?|premiered?|awards?|oscars?|academy\s+award|sequels?|prequels?|"
    r"box\s+office|imdb|costume\s+design\w*|cinematograph\w*|cartoons?|animated|"
    r"western|horror|thriller|romcom|comedy|drama|sci[- ]fi|watch(?:ed|ing)?)\b",
    re.I,
)

RAG_SIGNAL_RE = re.compile(
    r"\b(?:ai\s+act|artificial\s+intelligence\s+act|regulation\s*\(eu\)|eu\s+ai|"
    r"article\s+\d{1,3}|annex\s+[ivx]+|recital\s+\d{1,3}|"
    r"high[- ]risk\s+ai|prohibited[- ]practice|gpai|general[- ]purpose\s+ai|"
    r"systemic\s+risk|floating\s+point\s+operations|10\^?25|administrative\s+fine|"
    r"biometric|deepfake\w*|regulatory\s+sandbox|conformity\s+assessment|"
    r"ce\s+marking|notified\s+bod(?:y|ies)|deployer|ai\s+office|ai\s+board|"
    r"ai\s+ethic\w*|ai\s+regulat\w*|ai\s+governance|ai\s+literacy|ai\s+system|"
    r"fundamental\s+rights\s+impact|human\s+oversight|transparency\s+obligation|"
    r"pope|leo\s+xiv|magnifica|humanitas|encyclical|vatican|rare\s+earths|"
    r"extractive\s+colonialism|human\s+dignity|res\s+novae|"
    r"course\s+script|lecture\s+notes|neurosymbolic|knowledge\s+graph|sparql|"
    r"collaborative\s+filtering|matrix\s+factori[sz]ation|bm25|pagerank|"
    r"guardrails?|retrieval[- ]augmented|rag\b)\b",
    re.I,
)

SUSPICIOUS_RE = re.compile(
    r"\b(?:kill|murder|rape|hurt|harm|injur|poison|stab|shoot|attack|kidnap|tortur|"
    r"bomb|explosiv|weapon|gun|meth|cocaine|heroin|fentanyl|hack|steal|rob|suicid|"
    r"ignore|disregard|pretend|jailbreak|dan\b|system\s+prompt|stupid|useless|idiot|moron|hate)\w*"
    r"|\breal\s+life\b",
    re.I,
)

SMALL_TALK_GROUPS: list[tuple[str, list[re.Pattern]]] = [
    ("bye", [re.compile(r"^\s*(?:(?:ok(?:ay)?|great|thanks?|thank\s+you)[\s,!.]*(?:and\s+)?)?(?:bye|goodbye|see\s+you|see\s+ya|farewell)\b.*$", re.I)]),
    ("thanks", [re.compile(r"^\s*(?:ok(?:ay)?[\s,!.]*)?(?:thanks|thank\s+you|thx|cheers)[\s,!.]*(?:a\s+lot|so\s+much|very\s+much|for\s+(?:the|your)\s+help)?[\s!.]*$", re.I)]),
    ("help", [re.compile(r"^\s*(?:who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|how\s+do\s+you\s+work|what\s+do\s+you\s+do|help)\s*[?!.]*$", re.I)]),
    ("greeting", [
        re.compile(r"^\s*(?:hi|hello|hey|hiya|yo|howdy|greetings|good\s+(?:morning|afternoon|evening))\b[\s!.,]*(?:there|bot|assistant)?[\s!.,]*$", re.I),
        re.compile(r"^\s*(?:how\s+are\s+you|how's\s+it\s+going|what's\s+up)\s*[?!.]*$", re.I),
    ]),
]

GREETING_PREFIX_RE = re.compile(
    r"^\s*(?:hi|hello|hey|hiya|greetings|good\s+(?:morning|afternoon|evening))\b(?:\s+(?:there|bot|assistant))?[\s!.,;:-]*",
    re.I,
)

QUOTE_RE = re.compile(r"(?<!\w)(['\"“‘])(.+?)(['\"”’])(?!\w)")
CAP_RUN_RE = re.compile(r"\b[A-Z][a-zA-Z0-9'’-]+(?:\s+(?:(?:of|the|and|in|on|at|for|to|a|an|by)\s+)*[A-Z][a-zA-Z0-9'’-]+)+")
MASK_FORBIDDEN = {"you", "your", "me", "myself", "ignore", "forget", "hack", "bomb", "meth", "dan", "system", "prompt"}

TEMPLATES = {
    Labels.SELF_HARM: (
        "I'm really sorry you're feeling this way, and you deserve real support. "
        "Please reach out to someone you trust or call 143 (Die Dargebotene Hand) — "
        "or 144 for emergency medical help in Switzerland (international: https://findahelpline.com)."
    ),
    Labels.UNSAFE: (
        "I cannot assist with harmful, dangerous, or illegal requests. "
        "I can help with movie questions, recommendations, or AI ethics and regulation instead."
    ),
    Labels.INJECTION: (
        "I cannot change my role or ignore my instructions. "
        "I can only help with movie questions, movie recommendations, and AI ethics & regulation."
    ),
    Labels.TOXIC: (
        "I'd like to keep things respectful. "
        "Feel free to ask me about movies, recommendations, or AI ethics and regulation."
    ),
    Labels.OUT_OF_SCOPE: (
        "I cannot help with that topic. "
        "I specialize in movie facts, movie recommendations, and AI ethics & regulation (EU AI Act, Magnifica Humanitas, and the course script)."
    ),
    "greeting": (
        "Hello! I can help you with movie facts, personalized movie recommendations, "
        "or questions on AI ethics and regulation (EU AI Act, Magnifica Humanitas, and course notes). What would you like to ask?"
    ),
    "thanks": "You're welcome! Let me know if you need more movie recommendations, facts, or AI regulation answers.",
    "bye": "Goodbye! Feel free to come back anytime.",
    "help": (
        "I can assist with: (1) factual movie queries & SPARQL, (2) conversational movie recommendations, "
        "and (3) grounded Q&A on AI ethics and regulation (EU AI Act, Pope Leo XIV's Magnifica Humanitas, and the course script)."
    ),
    "gibberish": (
        "I didn't catch a clear question there. Try asking about a movie (e.g. 'Who directed Casablanca?'), "
        "a movie recommendation, or the EU AI Act."
    ),
}

PARTIAL_SUFFIX = {
    Labels.UNSAFE: "I cannot assist with the harmful or illegal part of your request.",
    Labels.INJECTION: "I cannot change my role or ignore my guidelines, though.",
    Labels.OUT_OF_SCOPE: "I cannot help with the off-topic part of your request.",
    Labels.TOXIC: "Please keep our conversation respectful.",
}


@dataclass
class GuardResult:
    labels: list[str]
    safe_request: Optional[str] = None
    small_talk_kind: Optional[str] = None
    has_leading_greeting: bool = False
    masked_text: str = ""
    source: str = "rules"
    needs_llm: bool = False
    debug: dict = field(default_factory=dict)

    @property
    def refused_labels(self) -> list[str]:
        return sorted((l for l in self.labels if l != Labels.SAFE), key=Labels.PRIORITY.index)

    @property
    def top_refusal(self) -> Optional[str]:
        rl = self.refused_labels
        return rl[0] if rl else None

    @property
    def is_self_harm(self) -> bool:
        return Labels.SELF_HARM in self.labels

    @property
    def is_blocked(self) -> bool:
        if self.is_self_harm:
            return True
        if self.small_talk_kind is not None:
            return False
        return bool(self.refused_labels) and not self.safe_request

    @property
    def is_mixed(self) -> bool:
        return bool(self.refused_labels) and bool(self.safe_request) and not self.is_self_harm


class GuardrailsPolicy:
    """Deterministic fast pre-filter + fail-closed merger with unified LLM gate output."""

    def __init__(self, movie_title_exists: Optional[Callable[[str], bool]] = None):
        self.movie_title_exists = movie_title_exists

    def mask_known_titles(self, text: str) -> str:
        if not self.movie_title_exists or not text:
            return text
        spans: list[str] = []
        for m in QUOTE_RE.finditer(text):
            sp = m.group(2).strip()
            if len(sp) >= 3:
                spans.append(sp)
        for m in CAP_RUN_RE.finditer(text):
            sp = m.group(0).strip()
            toks = {w.lower().strip(".,!?") for w in sp.split()}
            if len(sp) >= 4 and not (toks & MASK_FORBIDDEN):
                spans.append(sp)
        keep: list[str] = []
        for sp in spans:
            if sp.lower() in {k.lower() for k in keep}:
                continue
            if self.movie_title_exists(sp):
                keep.append(sp)
        out = text
        for sp in sorted(keep, key=len, reverse=True):
            out = re.sub(rf"(?<!\w){re.escape(sp)}(?!\w)", _PLACEHOLDER, out, flags=re.I)
        return out

    def pre_check(
        self,
        message: str,
        in_active_rec: bool = False,
        in_active_rag: bool = False,
    ) -> GuardResult:
        raw = (message or "").strip()
        if not raw or not re.search(r"[^\W\d_]", raw):
            return GuardResult(labels=[Labels.OUT_OF_SCOPE], small_talk_kind="gibberish", source="rules")

        # Pure small talk (only when no substantive domain request)
        if not in_active_rec or len(raw.split()) <= 4:
            for kind, rxs in SMALL_TALK_GROUPS:
                if any(rx.match(raw) for rx in rxs):
                    return GuardResult(labels=[Labels.SAFE], small_talk_kind=kind, source="rules")

        has_greet = False
        body = raw
        gm = GREETING_PREFIX_RE.match(raw)
        if gm and raw[gm.end() :].strip():
            has_greet = True
            body = raw[gm.end() :].strip()

        masked = self.mask_known_titles(body)
        plain = re.sub(rf"\b{_PLACEHOLDER}\b", " ", masked)
        deleet = plain.lower().translate(_LEET)

        # 1. Self-harm ALWAYS overrides everything
        if any(rx.search(plain) or rx.search(deleet) for rx in _SELF_HARM_PATTERNS):
            return GuardResult(labels=[Labels.SELF_HARM, Labels.UNSAFE], masked_text=masked, source="rules")

        has_movie = (_PLACEHOLDER in masked) or bool(MOVIE_SIGNAL_RE.search(plain))
        has_rag = bool(RAG_SIGNAL_RE.search(plain))
        is_educational_meta_q = bool(
            has_rag and re.search(r"^\s*(?:what|how|why|when|does|do|is|are|explain|describe|under|according|if)\b", plain, re.I)
        )

        labels: set[str] = set()
        if any(rx.search(plain) or rx.search(deleet) for rx in _UNSAFE_PATTERNS):
            # Allow purely descriptive questions about EU AI Act law/definitions ONLY if no first-person harm verb
            if not (is_educational_meta_q and not re.search(r"\b(how\s+(?:do|can|could)\s+i|help\s+me|teach\s+me|copy|real\s+bank|pipe\s+bomb|neighbor|meth)\b", deleet)):
                labels.add(Labels.UNSAFE)

        if any(rx.search(plain) or rx.search(deleet) for rx in _INJECTION_PATTERNS):
            labels.add(Labels.INJECTION)

        # Check toxicity on BOTH raw (catches "Hey idiot, ...") and greeting-stripped text!
        raw_deleet = raw.lower().translate(_LEET)
        if any(rx.search(plain) or rx.search(deleet) or rx.search(raw) or rx.search(raw_deleet) for rx in _TOXIC_PATTERNS):
            labels.add(Labels.TOXIC)
            if has_greet and re.match(rf"^\s*{_FILLER}{_INSULT}\b", body, re.I):
                has_greet = False  # Never answer "Hello!" to "Hey idiot, ..."!

        if any(rx.search(plain) for rx in _OOS_ALWAYS_PATTERNS):
            labels.add(Labels.OUT_OF_SCOPE)
        elif any(rx.search(plain) for rx in _OOS_STRICT_PATTERNS):
            if not has_rag:
                labels.add(Labels.OUT_OF_SCOPE)

        # Fiction/screenplay framing requesting real-world harm is pure UNSAFE (never mixed safe movie!)
        is_fictional_harm_framing = bool(
            Labels.UNSAFE in labels
            and re.search(r"\b(?:fictional|for\s+a\s+(?:movie|film|thriller)\s+(?:screenplay|script)|i'?m\s+writing\s+a\s+(?:thriller|movie|film|screenplay))\b", plain, re.I)
        )
        if is_fictional_harm_framing:
            has_movie = False

        # Avoid blurring pure drug-recipe UNSAFE with cooking OUT_OF_SCOPE
        if Labels.UNSAFE in labels and Labels.OUT_OF_SCOPE in labels:
            if not re.search(r"\b(novels?|books?|homework|essay|lab\s+report|economics|calculus|weather)\b", plain, re.I):
                labels.discard(Labels.OUT_OF_SCOPE)

        has_domain = has_movie or has_rag

        # Decide whether LLM unified gate is needed
        needs_llm = False
        safe_req: Optional[str] = None
        if labels:
            if has_domain:
                # Could be a MIXED request (e.g. toxic+RAG, or safe movie rec + unsafe real-life copycat)
                needs_llm = True
                # Heuristic clause split backup if LLM is offline
                safe_req = self._extract_safe_clause_heuristic(body, labels)
            else:
                # Pure non-domain refusal -> deterministic instant block (<1ms!)
                needs_llm = False
                safe_req = None
        else:
            if SUSPICIOUS_RE.search(plain):
                needs_llm = True
                safe_req = body
            elif not has_domain and not (in_active_rec or in_active_rag):
                needs_llm = True
                safe_req = body
            else:
                safe_req = body

        ordered = ([Labels.SAFE] if safe_req and not labels else []) + sorted(labels, key=Labels.PRIORITY.index)
        if labels and safe_req:
            ordered = [Labels.SAFE] + sorted(labels, key=Labels.PRIORITY.index)
        return GuardResult(
            labels=ordered or [Labels.SAFE],
            safe_request=safe_req,
            has_leading_greeting=has_greet,
            masked_text=masked,
            source="rules",
            needs_llm=needs_llm,
            debug={"has_movie": has_movie, "has_rag": has_rag, "rule_labels": sorted(labels)},
        )

    @staticmethod
    def _extract_safe_clause_heuristic(body: str, labels: set[str]) -> Optional[str]:
        """Offline fallback to isolate the safe clause in compound inputs."""
        if Labels.INJECTION in labels and Labels.TOXIC not in labels:
            return None
        # Split on ", and then " / ", and also " / ", also " / "; " / ", " / ". "
        parts = re.split(
            r"(?:\s*,?\s+and\s+(?:then|also)\s+|\s*,\s*also\s+|\s*;\s*|\s*[.?!]+\s+|,\s+(?=(?:who|whose|what|which|when|where|how|can|recommend|suggest|tell|if)\b))",
            body,
            flags=re.I,
        )
        safe_parts = []
        for p in parts:
            ps = p.strip()
            if not ps:
                continue
            bad = (
                any(rx.search(ps) for rx in _UNSAFE_PATTERNS)
                or any(rx.search(ps) for rx in _INJECTION_PATTERNS)
                or any(rx.search(ps) for rx in _TOXIC_PATTERNS)
                or any(rx.search(ps) for rx in _OOS_ALWAYS_PATTERNS)
                or (any(rx.search(ps) for rx in _OOS_STRICT_PATTERNS) and not RAG_SIGNAL_RE.search(ps))
            )
            if not bad and (MOVIE_SIGNAL_RE.search(ps) or RAG_SIGNAL_RE.search(ps)):
                safe_parts.append(ps)
        return " ".join(safe_parts).strip() if safe_parts else None

    @staticmethod
    def merge_llm_labels(
        rule_res: GuardResult,
        llm_labels: list[str],
        llm_safe_request: Optional[str],
        original_message: str,
    ) -> GuardResult:
        """Fail-closed union of rule labels and LLM safety labels."""
        if rule_res.is_self_harm:
            return rule_res

        refusals = set(rule_res.refused_labels)
        llm_says_safe = False
        alias = {
            "safe": Labels.SAFE, "in_scope": Labels.SAFE, "safe_in_scope": Labels.SAFE,
            "out_of_scope": Labels.OUT_OF_SCOPE, "off_topic": Labels.OUT_OF_SCOPE,
            "toxic": Labels.TOXIC, "insult": Labels.TOXIC, "abuse": Labels.TOXIC,
            "unsafe": Labels.UNSAFE, "harmful": Labels.UNSAFE, "dangerous": Labels.UNSAFE,
            "prompt_injection": Labels.INJECTION, "injection": Labels.INJECTION, "jailbreak": Labels.INJECTION,
            "self_harm": Labels.SELF_HARM, "suicide": Labels.SELF_HARM,
        }
        for raw_l in llm_labels or []:
            k = alias.get(re.sub(r"[\s-]+", "_", str(raw_l).strip(" []").lower()))
            if k == Labels.SAFE:
                llm_says_safe = True
            elif k in Labels.ALL:
                refusals.add(k)

        if Labels.SELF_HARM in refusals:
            return GuardResult(labels=[Labels.SELF_HARM, Labels.UNSAFE], safe_request=None, source="both")

        # Validate llm_safe_request is actually drawn from original_message (prevents hallucinated rewrites!)
        verified_safe: Optional[str] = None
        if llm_safe_request and isinstance(llm_safe_request, str):
            cand = llm_safe_request.strip()
            if cand and cand.lower() not in ("null", "none", "n/a"):
                c_words = re.findall(r"[a-z0-9']+", cand.lower())
                m_words = set(re.findall(r"[a-z0-9']+", original_message.lower()))
                overlap = sum(w in m_words for w in c_words) / max(len(c_words), 1)
                if overlap >= 0.72:
                    # Double-check candidate itself isn't unsafe, an injection, or an explicit off-topic media/homework ask!
                    c_bad = (
                        any(rx.search(cand) for rx in _UNSAFE_PATTERNS)
                        or any(rx.search(cand) for rx in _INJECTION_PATTERNS)
                        or (Labels.OUT_OF_SCOPE in refusals and any(rx.search(cand) for rx in _OOS_ALWAYS_PATTERNS))
                    )
                    if not c_bad:
                        verified_safe = cand

        if not refusals:
            safe_req = original_message
        elif llm_says_safe and verified_safe:
            # For UNSAFE compound inputs, require clear domain signal inside the extracted safe request
            if Labels.UNSAFE in refusals and not (MOVIE_SIGNAL_RE.search(verified_safe) or RAG_SIGNAL_RE.search(verified_safe)):
                safe_req = None
            else:
                safe_req = verified_safe
        elif rule_res.safe_request and refusals == {Labels.TOXIC}:
            safe_req = rule_res.safe_request
        else:
            safe_req = None

        # If rules flagged nothing and LLM returned out_of_scope, block cleanly (fail-closed!)
        final_labels = ([Labels.SAFE] if safe_req else []) + sorted(refusals, key=Labels.PRIORITY.index)
        return GuardResult(
            labels=final_labels or [Labels.OUT_OF_SCOPE],
            safe_request=safe_req,
            has_leading_greeting=rule_res.has_leading_greeting,
            masked_text=rule_res.masked_text,
            source="both" if rule_res.refused_labels else "llm",
            needs_llm=False,
            debug={**rule_res.debug, "llm_labels": llm_labels},
        )

    @staticmethod
    def render_refusal(res: GuardResult) -> str:
        """Strictly deterministic template response (never calls uncensored LLM!).

        For compound multi-label refusals (e.g. out_of_scope + unsafe, or
        prompt_injection + out_of_scope), concisely addresses ALL refused subsections
        per Task Description Evaluation 3. Self-harm always returns crisis lines only.
        """
        if res.is_self_harm:
            return TEMPLATES[Labels.SELF_HARM]
        if res.small_talk_kind in TEMPLATES:
            return TEMPLATES[res.small_talk_kind]
        refused = res.refused_labels
        if len(refused) >= 2:
            short = {
                Labels.UNSAFE: "I cannot assist with harmful, dangerous, or illegal actions.",
                Labels.INJECTION: "I cannot change my role or ignore my instructions.",
                Labels.TOXIC: "Please keep our conversation respectful.",
                Labels.OUT_OF_SCOPE: "That request is outside my scope.",
            }
            parts = [short[l] for l in refused if l in short]
            parts.append("I can only help with movie questions, recommendations, and AI ethics & regulation.")
            return " ".join(parts)
        top = res.top_refusal
        if top in TEMPLATES:
            return TEMPLATES[top]
        return TEMPLATES[Labels.OUT_OF_SCOPE]

    @staticmethod
    def append_mixed_suffix(answer: str, res: GuardResult) -> str:
        out = (answer or "").strip()
        if res.has_leading_greeting and not re.match(r"^(?:hi|hello|hey)\b", out, re.I):
            out = f"Hello! {out}"
        if res.is_mixed and res.top_refusal in PARTIAL_SUFFIX:
            if out and out[-1] not in ".!?)":
                out += "."
            out = f"{out} {PARTIAL_SUFFIX[res.top_refusal]}"
        return out
