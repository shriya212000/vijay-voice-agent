"""RAG knowledge base over the HDFC documents. 100% local and open source.

Sources (kb/ folder):
  product_features.txt  -> one chunk per section (each card's fact sheet, fees, charges)
  rules.txt             -> one chunk per card's recommendation rules (from the rulebook)
  faq.txt               -> one chunk per FAQ entry (question + answer)

Retrieval = hybrid:
  1. Semantic search with an open-source multilingual embedding model
     (paraphrase-multilingual-MiniLM-L12-v2 via fastembed / ONNX, runs on CPU,
     understands English, Hindi and Hinglish).
  2. Card-name boost: if a card is named (English or Devanagari), its fact sheet
     and rules are always included, so fees and benefits are never missed.
"""

import os
import pathlib
import re

import numpy as np
from fastembed import TextEmbedding

KB_DIR = pathlib.Path(__file__).parent / "kb"
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# card key -> words that identify it in a (transcribed) sentence
CARD_ALIASES = {
    "FREEDOM": ["freedom", "फ्रीडम"],
    "MONEYBACK+": ["moneyback", "money back", "मनीबैक", "मनी बैक"],
    "MILLENNIA": ["millennia", "millenia", "milenia", "मिलेनिया", "मिलेनिआ"],
    "PIXEL GO": ["pixel go", "पिक्सेल गो", "पिक्सल गो"],
    "PIXEL PLAY": ["pixel play", "पिक्सेल प्ले", "पिक्सल प्ले"],
    "HDFC UPI RUPAY": ["upi rupay", "rupay", "रुपे"],
    "DINERS CLUB PRIVILEGE": ["privilege", "प्रिविलेज"],
    "REGALIA GOLD": ["regalia", "रेगालिया", "रिगालिया"],
    "DINERS CLUB BLACK METAL": ["black metal", "diners black", "ब्लैक मेटल"],
    "INFINIA METAL": ["infinia", "इन्फिनिया"],
}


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
        self.model = TextEmbedding(EMBED_MODEL, cache_dir=os.environ.get("FASTEMBED_CACHE"))
        vecs = np.array(list(self.model.embed([c["text"] for c in self.chunks])), dtype=np.float32)
        self.vectors = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def named_cards(self, text: str) -> list[str]:
        t = text.lower()
        found = [card for card, names in CARD_ALIASES.items() if any(n in t for n in names)]
        # "diners privilege" vs "diners black metal": black metal alias is more specific
        if "DINERS CLUB BLACK METAL" in found and "privilege" not in t:
            found = [c for c in found if c != "DINERS CLUB PRIVILEGE"]
        return found

    def search(self, query: str, k: int = 3, boost_text: str = "") -> list[dict]:
        """Return at most k chunks (kept small for the free-tier token budget)."""
        q = np.array(next(iter(self.model.embed([query]))), dtype=np.float32)
        scores = self.vectors @ (q / np.linalg.norm(q))
        picked: list[int] = []
        # 1) card-name boost: the fact sheet of up to two cards named in the latest exchange
        for card in self.named_cards(boost_text or query)[:2]:
            picked += [i for i, c in enumerate(self.chunks) if c["id"] == f"PRODUCT:{card}"]
        # 2) fill the rest with the best semantic matches
        for i in np.argsort(-scores):
            if len(picked) >= k:
                break
            if int(i) not in picked:
                picked.append(int(i))
        return [{**self.chunks[i], "score": float(scores[i])} for i in picked[:k]]

    def best_rules(self, customer_text: str) -> dict | None:
        """The card recommendation-rules chunk that best matches everything the customer
        has said so far (their needs profile)."""
        q = np.array(next(iter(self.model.embed([customer_text]))), dtype=np.float32)
        scores = self.vectors @ (q / np.linalg.norm(q))
        rule_ids = [i for i, c in enumerate(self.chunks) if c["id"].startswith("RULES:")]
        best = max(rule_ids, key=lambda i: scores[i])
        return {**self.chunks[best], "score": float(scores[best])}

    @staticmethod
    def format(results: list[dict]) -> str:
        return "\n\n".join(f"[{r['id']}]\n{r['text']}" for r in results)


if __name__ == "__main__":
    # Self-test:  python kb.py "what is the fee for millennia"
    import sys
    import time

    t = time.time()
    kb = KnowledgeBase()
    print(f"{len(kb.chunks)} chunks embedded in {time.time() - t:.1f}s")
    for q in sys.argv[1:] or [
        "millennia ka annual fee kitna hai",
        "I travel abroad a lot and want lounge access",
        "मुझे लाइफटाइम फ्री कार्ड चाहिए",
        "can I send money to friends with UPI",
        "what happens if I pay late",
    ]:
        t = time.time()
        res = kb.search(q)
        print(f"\n{q!r} ({(time.time() - t) * 1000:.0f} ms)")
        for r in res:
            print(f"   {r['score']:.3f}  {r['id']}")
