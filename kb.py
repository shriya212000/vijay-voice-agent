"""RAG knowledge base over the HDFC documents. 100% local and open source.

Sources (kb/ folder):
  product_features.txt  -> one chunk per section (each card's fact sheet, fees, charges)
  rules.txt             -> one chunk per card's recommendation rules (from the rulebook)
  faq.txt               -> one chunk per FAQ entry (question + answer)

Every chunk is tagged with the card(s) it states facts about (general chunks: no tag).

Retrieval each turn (see retrieve()):
  1. Card focus: the cards being discussed are tracked across turns (update_focus), so
     "what's the forex markup on that card?" still means the card pitched earlier.
     Their fact sheets are always given to the LLM.
  2. Card filter: other chunks are found by meaning (multilingual embeddings), but while
     cards are in focus, chunks about OTHER cards are dropped, so another card's numbers
     can never be mixed in.
  3. Rules: while discovering needs (no card yet, or the customer asks for another
     option), the best-matching card's recommendation rules are added, scored with
     need keywords (English, Hindi, Hinglish, with negation: "no travel") plus meaning.
     Once a card is in focus, only that card's rules are given.
"""

import os
import pathlib
import re

import numpy as np
from fastembed import TextEmbedding

KB_DIR = pathlib.Path(__file__).parent / "kb"
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MAX_FOCUS = 3

# card key -> words that identify it in a (transcribed) sentence
CARD_ALIASES = {
    "FREEDOM": ["freedom", "फ्रीडम"],
    "MONEYBACK+": ["moneyback", "money back", "मनीबैक", "मनी बैक"],
    "MILLENNIA": ["millennia", "millenia", "milenia", "millenium", "मिलेनिया", "मिलेनिआ", "मिलेनियम"],
    "PIXEL GO": ["pixel go", "पिक्सेल गो", "पिक्सल गो"],
    "PIXEL PLAY": ["pixel play", "पिक्सेल प्ले", "पिक्सल प्ले"],
    "HDFC UPI RUPAY": ["upi rupay", "upi card", "upi credit card", "rupay card", "यूपीआई कार्ड", "यूपीआई रुपे", "रुपे कार्ड"],
    "DINERS CLUB PRIVILEGE": ["privilege", "diners", "प्रिविलेज", "डाइनर्स"],
    "REGALIA GOLD": ["regalia", "regaliya", "रेगालिया", "रिगालिया", "रेगलिया"],
    "DINERS CLUB BLACK METAL": ["black metal", "diners black", "ब्लैक मेटल"],
    "INFINIA METAL": ["infinia", "infinity metal", "इन्फिनिया", "इनफिनिया"],
}
GENERIC_PIXEL = ["pixel", "पिक्सेल", "पिक्सल"]  # "pixel" alone = both PIXEL cards

FAQ_PREFIX = {
    "FREEDOM": "FREEDOM", "MONEYBACK_PLUS": "MONEYBACK+", "MILLENNIA": "MILLENNIA",
    "PIXEL_GO": "PIXEL GO", "PIXEL_PLAY": "PIXEL PLAY", "UPI_RUPAY": "HDFC UPI RUPAY",
    "DINERS_PRIVILEGE": "DINERS CLUB PRIVILEGE", "REGALIA_GOLD": "REGALIA GOLD",
    "DINERS_BLACK_METAL": "DINERS CLUB BLACK METAL", "INFINIA_METAL": "INFINIA METAL",
}

# Customer asks for something other than the card in focus -> go back to needs matching
OTHER_OPTION = re.compile(
    r"\b(other|another|else|different|alternative|instead|cheaper|lower fee|less fee|better|"
    r"forget|actually|rather|koi aur|aur koi|dusra|doosra)\b|दूसरा|दूसरी|और कोई|कोई और|सस्ता",
    re.I,
)
NEGATION = re.compile(r"\b(no|not|don'?t|dont|never|without|forget|nahi|nahin|na)\b|नहीं|ना\b", re.I)

# need keyword -> {card: weight}. From the rulebook's segments (Section 6).
NEED_KEYWORDS: list[tuple[str, dict[str, float]]] = [
    # B: online shopping and cashback
    (r"online|amazon|flipkart|myntra|ajio|e-?commerce|ऑनलाइन|अमेज़न|फ्लिपकार्ट",
     {"MILLENNIA": 2, "MONEYBACK+": 0.5, "PIXEL PLAY": 0.5}),
    (r"shopping|shop\b|शॉपिंग", {"MILLENNIA": 1, "MONEYBACK+": 0.7, "PIXEL PLAY": 0.5}),
    (r"cash ?back|कैशबैक", {"MILLENNIA": 1.5, "PIXEL GO": 0.7, "MONEYBACK+": 0.5}),
    (r"swiggy|zomato|food delivery|order food|स्विगी|ज़ोमैटो|जोमैटो", {"MILLENNIA": 2, "PIXEL PLAY": 1}),
    (r"choose (my )?(own )?(reward )?categor|pick (my )?categor|packs?\b|customi[sz]|personali[sz]",
     {"PIXEL PLAY": 3}),
    # A: everyday, groceries, first card
    (r"grocer|household|supermarket|bigbasket|kirana|किराना|राशन", {"MONEYBACK+": 2.5}),
    (r"everyday|daily|बिल|रोज़|रोज", {"FREEDOM": 1, "MONEYBACK+": 1}),
    (r"first (credit )?card|pehla card|पहला (क्रेडिट )?कार्ड|simple|basic|spend very little|very little",
     {"FREEDOM": 2, "PIXEL GO": 1}),
    (r"low fee|lower fee|cheap|affordable|कम फीस", {"MONEYBACK+": 1, "FREEDOM": 1, "PIXEL GO": 0.5}),
    (r"lifetime free|life ?time free|no (annual )?fee|zero fee|free card|लाइफटाइम फ्री|फ्री कार्ड",
     {"PIXEL GO": 2, "PIXEL PLAY": 1.5}),
    # E: digital, UPI
    (r"digital|app\b|phone|mobile|डिजिटल|ऐप", {"PIXEL GO": 1.5, "PIXEL PLAY": 1}),
    (r"upi|qr|scan|यूपीआई|क्यूआर|स्कैन", {"HDFC UPI RUPAY": 3}),
    # C: dining and entertainment
    (r"dining|dine|eat out|restaurant|movies?|entertainment|खाना|रेस्टोरेंट|मूवी|फिल्म",
     {"DINERS CLUB PRIVILEGE": 3}),
    # D: travel
    (r"travel|trips?\b|fly|flights?|hotels?|airport|lounge|ट्रैवल|यात्रा|फ्लाइट|होटल|लाउंज|एयरपोर्ट",
     {"REGALIA GOLD": 2, "DINERS CLUB BLACK METAL": 0.7, "DINERS CLUB PRIVILEGE": 0.3}),
    # F: premium international
    (r"abroad|international|overseas|foreign|विदेश|इंटरनेशनल", {"DINERS CLUB BLACK METAL": 1.5, "REGALIA GOLD": 1}),
    (r"luxury|premium|golf|concierge|high fee|लग्ज़री|प्रीमियम|गोल्फ", {"DINERS CLUB BLACK METAL": 2.5, "INFINIA METAL": 1}),
    (r"invit", {"INFINIA METAL": 3}),
]


# Indian credit-card jargon the embedding model doesn't know -> words used in the documents
GLOSSARY = [
    (r"cibil|experian|credit bureau|credit report", "credit score"),
    (r"\bkyc\b|pan card|aadhaar|salary slip|payslip|\bitr\b", "documents"),
    (r"salary|income|kamai|kamaai|तनख्वाह|सैलरी", "eligibility income"),
    (r"roll ?over|carry forward|revolv|minimum due|min due", "interest minimum due"),
    (r"\bemi\b|instal?ments?|किस्त", "convert to EMI"),
    (r"forex|foreign currency|abroad spend|international transaction", "forex markup"),
    (r"maaf|माफ़|माफ|waive", "fee waiver"),
    (r"chori|चोरी|stolen|kho gaya|खो गया", "lost card fraud"),
]


def expand_query(text: str) -> str:
    extra = [words for pattern, words in GLOSSARY if re.search(pattern, text, re.I)]
    return text + (" (" + ", ".join(extra) + ")" if extra else "")


def _section_chunks(filename: str, prefix: str, skip_lines: int) -> list[dict]:
    """Split a document on heading lines like 'Millennia | Product fact sheet'."""
    lines = (KB_DIR / filename).read_text().splitlines()[skip_lines:]
    chunks, cur = [], None
    for line in lines:
        line = line.strip()
        if not line or line.startswith(("Source:", "Sources:")):
            continue
        if " | " in line and len(line) < 80 and not line.startswith("http"):
            if cur:
                chunks.append(cur)
            cur = {"key": line.split(" | ")[0].upper(), "lines": [line]}
        elif cur:
            cur["lines"].append(line)
    if cur:
        chunks.append(cur)
    return [
        {"id": f"{prefix}:{c['key']}", "key": c["key"], "text": "\n".join(c["lines"])}
        for c in chunks
    ]


def _faq_chunks() -> list[dict]:
    text = (KB_DIR / "faq.txt").read_text()
    out = []
    for m in re.finditer(
        r"^([A-Z_]+-?\d+) \| (.+?)\nAnswer: (.+?)(?=\n(?:Source|Pricing|Charges|Reviewed):)",
        text,
        re.M | re.S,
    ):
        fid, q, a = m.groups()
        out.append({"id": f"FAQ:{fid}", "key": "", "text": f"Q: {q.strip()}\nA: {a.strip()}"})
    return out


def _alias_pattern(alias: str) -> re.Pattern:
    # whole-word match for Latin aliases ("privilege" must not match "privileges")
    if alias.isascii():
        return re.compile(r"(?<![a-z])" + re.escape(alias) + r"(?![a-z])", re.I)
    return re.compile(re.escape(alias))


_ALIAS_RE = {card: [_alias_pattern(a) for a in names] for card, names in CARD_ALIASES.items()}
_PIXEL_RE = [_alias_pattern(a) for a in GENERIC_PIXEL]


def named_cards(text: str) -> list[str]:
    """Cards named in a sentence, in the order they are mentioned."""
    found: dict[str, int] = {}
    for card, pats in _ALIAS_RE.items():
        hits = [m.start() for p in pats for m in p.finditer(text)]
        if hits:
            found[card] = min(hits)
    # "diners black metal": the Black Metal alias is more specific than "diners"
    if "DINERS CLUB BLACK METAL" in found and not _ALIAS_RE["DINERS CLUB PRIVILEGE"][0].search(text):
        found.pop("DINERS CLUB PRIVILEGE", None)
    # "pixel" with neither "go" nor "play" = both PIXEL cards
    if "PIXEL GO" not in found and "PIXEL PLAY" not in found:
        hits = [m.start() for p in _PIXEL_RE for m in p.finditer(text)]
        if hits:
            found["PIXEL GO"] = found["PIXEL PLAY"] = min(hits)
            # "PIXEL RuPay" is the PIXEL card's RuPay variant, not the UPI RuPay card
            if not re.search(r"upi rupay|upi card|यूपीआई", text, re.I):
                found.pop("HDFC UPI RUPAY", None)
    return sorted(found, key=lambda c: found[c])


def _chunk_cards(chunk: dict) -> frozenset[str]:
    kind, name = chunk["id"].split(":", 1)
    if kind in ("PRODUCT", "RULES"):
        return frozenset() if name in ("COMMON SOC", "SEGMENTS AND FILTERS") else frozenset({name})
    prefix = name.rsplit("-", 1)[0]
    if prefix in FAQ_PREFIX:
        return frozenset({FAQ_PREFIX[prefix]})
    return frozenset(named_cards(chunk["text"]))  # general FAQ that quotes specific cards


class KnowledgeBase:
    def __init__(self) -> None:
        meta = {"PRODUCT:EXECUTIVE SUMMARY", "PRODUCT:RELEASE CHECKLIST", "PRODUCT:COMMERCIAL OVERVIEW"}
        self.chunks = [
            c
            for c in _section_chunks("product_features.txt", "PRODUCT", 2)
            + _section_chunks("rules.txt", "RULES", 2)
            + _faq_chunks()
            if c["id"] not in meta  # fee overview is always in the prompt (catalogue.txt)
        ]
        for c in self.chunks:
            c["cards"] = _chunk_cards(c)
        self.by_id = {c["id"]: c for c in self.chunks}
        self.model = TextEmbedding(EMBED_MODEL, cache_dir=os.environ.get("FASTEMBED_CACHE"))
        vecs = np.array(list(self.model.embed([c["text"] for c in self.chunks])), dtype=np.float32)
        self.vectors = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    # ---------- helpers ----------
    @staticmethod
    def named_cards(text: str) -> list[str]:
        return named_cards(text)

    def _scores(self, text: str) -> np.ndarray:
        q = np.array(next(iter(self.model.embed([expand_query(text)]))), dtype=np.float32)
        return self.vectors @ (q / np.linalg.norm(q))

    @staticmethod
    def update_focus(prior: list[str], agent_text: str, user_text: str) -> list[str]:
        """Cards being discussed after this turn: what the customer just named, then what
        Vijay just named, then what was already in focus (most recent first, max 3)."""
        order = named_cards(user_text) + named_cards(agent_text) + list(prior)
        return list(dict.fromkeys(order))[:MAX_FOCUS]

    @staticmethod
    def wants_other_option(user_text: str) -> bool:
        return bool(OTHER_OPTION.search(user_text)) and not named_cards(user_text)

    @staticmethod
    def need_scores(text: str) -> dict[str, float]:
        """Keyword evidence for each card from what the customer said (negations skipped)."""
        scores: dict[str, float] = {}
        for pattern, weights in NEED_KEYWORDS:
            for m in re.finditer(pattern, text, re.I):
                before = text[max(0, m.start() - 25): m.start()]
                after = text[m.end(): m.end() + 15]
                if NEGATION.search(before) or re.search(r"^\W*\w*\s*(nahi|nahin|नहीं)", after, re.I):
                    continue
                for card, w in weights.items():
                    scores[card] = scores.get(card, 0.0) + w
        return scores

    # ---------- retrieval ----------
    def best_rules(self, customer_text: str) -> dict:
        """The card rules that best match the customer's needs: keywords first, meaning as tie-break."""
        sem = self._scores(customer_text)
        kw = self.need_scores(customer_text)
        rule_ids = [i for i, c in enumerate(self.chunks)
                    if c["id"].startswith("RULES:") and c["cards"]]  # skip the general segments chunk
        best = max(rule_ids, key=lambda i: kw.get(self.chunks[i]["key"], 0.0) + float(sem[i]))
        if not kw:  # no clear need stated yet: give the segment guide instead of guessing a card
            seg = self.by_id.get("RULES:SEGMENTS AND FILTERS")
            if seg and float(sem[best]) < 0.45:
                return {**seg, "score": 0.0}
        return {**self.chunks[best], "score": float(sem[best])}

    def retrieve(self, user_text: str, focus: list[str], needs_text: str = "", k_semantic: int = 2) -> list[dict]:
        """What the LLM gets this turn (see module docstring)."""
        exploring = not focus or self.wants_other_option(user_text)
        picked: list[dict] = [self.by_id[f"PRODUCT:{c}"] for c in focus if f"PRODUCT:{c}" in self.by_id]
        allowed = None if exploring else frozenset(focus)
        n_sem = 1 if len(picked) >= 2 else k_semantic
        sem = self._scores(user_text)
        for i in np.argsort(-sem):
            if n_sem == 0:
                break
            c = self.chunks[int(i)]
            if c["id"].startswith("RULES:") or c in picked:
                continue
            if allowed is not None and not c["cards"] <= allowed:
                continue  # never hand over another card's facts while discussing this one
            picked.append(c)
            n_sem -= 1
        if exploring:
            rules = self.best_rules(user_text if focus else (needs_text or user_text))
        else:
            rules = self.by_id.get(f"RULES:{focus[0]}")
        if rules and rules["id"] not in {c["id"] for c in picked}:
            picked.append(rules)
        return picked

    def search(self, query: str, k: int = 3, boost_text: str = "") -> list[dict]:
        """Used by the search_knowledge_base tool: cards named in the query, then meaning."""
        focus = named_cards(query) or named_cards(boost_text)
        return self.retrieve(query, focus=focus[:MAX_FOCUS], k_semantic=k)

    @staticmethod
    def format(results: list[dict], focus: list[str] | None = None) -> str:
        def label(r: dict) -> str:
            about = ", ".join(sorted(r["cards"])) if r.get("cards") else "general"
            return f"[{r['id']} | about: {about}]"
        return "\n\n".join(f"{label(r)}\n{r['text']}" for r in results)


if __name__ == "__main__":
    # Self-test:  python kb.py "what is the fee for millennia"
    import sys
    import time

    t = time.time()
    kb = KnowledgeBase()
    print(f"{len(kb.chunks)} chunks embedded in {time.time() - t:.1f}s")
    for q in sys.argv[1:] or ["millennia ka annual fee kitna hai", "I travel abroad a lot and want lounge access"]:
        focus = kb.update_focus([], "", q)
        print(f"\n{q!r} focus={focus}")
        for r in kb.retrieve(q, focus=focus, needs_text=q):
            print(f"   {r['id']}")
