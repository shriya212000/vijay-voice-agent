"""Card recommendation engine (deterministic, rulebook-driven).

The LLM listens and fills in the customer profile; this engine decides:
  * which question to ask next (only questions that matter for the cards still in play), and
  * which card to recommend once every prerequisite for that card is known.

How it decides (all from the product rulebook and product fact sheets):
  1. Basics first: primary need, then monthly spend.
  2. Need-specific follow-ups, e.g.
       everyday / groceries -> is UPI QR payment a must? cashback or points?
       travel               -> domestic or international? how often?
       online shopping      -> fixed cashback or choose-your-own categories?
  3. Fee preference (lifetime-free / low / mid / premium).
  4. Score all 10 cards on need, spend band, reward style, travel pattern and forex.
  5. Hard gates (never broken):
       fee above the customer's limit; PIXEL for existing HDFC or former PIXEL cardholders;
       UPI RuPay without an existing HDFC card; INFINIA without an invitation;
       Black Metal without a premium need, premium fee acceptance, high spend and income fit;
       Regalia Gold / Millennia / Privilege below published income; nothing for customers
       struggling with existing debt.
  6. Before recommending the top card, ask its prerequisites (e.g. PIXEL -> existing HDFC
     card? ever held PIXEL?). If the answer blocks it, the next card is considered.
  7. If an unanswered question could still change the winner, ask it (value of information).
  8. Recommend the winner with reasons and must-say caveats, plus one alternative.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

FR, MB, MIL = "FREEDOM", "MONEYBACK+", "MILLENNIA"
PG, PP, UPI = "PIXEL GO", "PIXEL PLAY", "HDFC UPI RUPAY"
DCP, RG, DBM, INF = "DINERS CLUB PRIVILEGE", "REGALIA GOLD", "DINERS CLUB BLACK METAL", "INFINIA METAL"
CARDS = [FR, MB, MIL, PG, PP, UPI, DCP, RG, DBM, INF]
NAMES = {FR: "Freedom", MB: "MoneyBack+", MIL: "Millennia", PG: "PIXEL Go", PP: "PIXEL Play",
         UPI: "HDFC UPI RuPay", DCP: "Diners Club Privilege", RG: "Regalia Gold",
         DBM: "Diners Club Black Metal", INF: "INFINIA Metal"}

# ---------- allowed values for each profile field ----------
VALUES = {
    "need": ["everyday", "groceries", "online_shopping", "dining", "travel", "upi", "premium"],
    "spend": ["very_low", "low", "moderate", "high", "very_high"],
    "reward": ["cashback", "points", "personalised", "lifestyle", "simple"],
    "fee": ["ltf", "low", "mid", "premium"],
    "travel_scope": ["domestic", "international"],
    "travel_freq": ["occasional", "regular", "frequent"],
    # monthly-equivalent income: salaried = net monthly salary; self-employed = annual ITR income / 12
    "income": ["below_12k", "12k_20k", "20k_25k", "25k_35k", "35k_50k", "50k_1l", "1l_1_5l", "1_5l_2_5l", "above_2_5l"],
    "age": ["under_21", "21_40", "41_60", "61_65", "over_65"],
    "employment": ["salaried", "self_employed"],
    "govt_employee": [True, False],
    "upi_must": [True, False], "has_hdfc": [True, False], "prior_pixel": [True, False],
    "digital_first": [True, False], "premium_ok": [True, False], "infinia_invite": [True, False],
    "debt_stress": [True, False],
}
SPEND_ORDER = VALUES["spend"]
INCOME_ORDER = VALUES["income"]

# ---------- questions (the LLM phrases them naturally, one at a time) ----------
QUESTIONS = {
    "need": "Where do you spend the most: everyday expenses, groceries, online shopping, dining and movies, travel, or UPI QR payments?",
    "spend": "Roughly how much do you spend in a month?",
    "upi_must": "Do you pay a lot by scanning UPI QR codes, and is using UPI on the credit card a must for you?",
    "reward": "Do you prefer direct cashback, reward points, choosing your own reward categories, or just a simple card?",
    "travel_scope": "Do you travel mostly within India, or internationally as well?",
    "travel_freq": "How often do you travel: once or twice a year, every few months, or almost every month?",
    "fee": "On fees, would you like a lifetime-free card, a low fee up to about one thousand rupees, a mid fee up to about two and a half thousand, or are you fine with a premium fee for top benefits?",
    "has_hdfc": "Do you already have an HDFC Bank credit card?",
    "prior_pixel": "Have you ever held an HDFC PIXEL credit card before?",
    "digital_first": "Would you like to manage the card fully in a mobile app?",
    "premium_ok": "Premium travel cards cost about ten thousand rupees a year plus GST, with unlimited lounge access and a two percent forex markup. Is that fee comfortable for you?",
    "income": "To check basic eligibility, roughly what is your monthly income?",
    "age": "May I know your age? It helps me check basic eligibility.",
    "employment": "Are you salaried or self-employed?",
    "govt_employee": "Do you work for the government or a private company?",
    "infinia_invite": "Have you received an invitation from HDFC Bank for the INFINIA card?",
}

# ---------- card facts used by the engine (from the product fact sheets) ----------
FEE = {FR: 500, MB: 500, MIL: 1000, PG: 250, PP: 500, UPI: 99, DCP: 1000, RG: 2500, DBM: 10000, INF: 12500}
LTF_CAMPAIGN = {PG, PP}                       # lifetime-free campaign till 31 Dec 2026, bank confirms
UPI_CAPABLE = {UPI, PG, PP}                   # UPI RuPay, PIXEL Go/Play RuPay variants
FOREX = {RG: 2.0, DBM: 2.0, INF: 2.0}         # others 3.5%
FEE_CAP = {"ltf": 0, "low": 1000, "mid": 2500, "premium": 10**9}
# Published preliminary eligibility (product fact sheets). Income as monthly-equivalent bands.
SALARIED_MIN = {FR: "12k_20k", PG: "12k_20k", MB: "20k_25k", PP: "25k_35k", MIL: "35k_50k", DCP: "35k_50k",
                RG: "1_5l_2_5l", DBM: "above_2_5l"}       # RG: > 1 lakh for government employees
SELF_EMPLOYED_MIN = {FR: "50k_1l", PG: "50k_1l", MB: "50k_1l", PP: "50k_1l", MIL: "50k_1l", DCP: "50k_1l",
                     RG: "1_5l_2_5l", DBM: "above_2_5l"}  # ITR > 6 lakh / 18 lakh / 30 lakh a year
NEEDS_ELIGIBILITY = set(SALARIED_MIN)                     # UPI RuPay: existing cardholder; INFINIA: invitation
SPEND_FIT = {
    FR: {"very_low", "low"}, MB: {"low", "moderate"}, MIL: {"low", "moderate", "high", "very_high"},
    PG: {"very_low", "low", "moderate"}, PP: {"low", "moderate", "high"}, UPI: set(SPEND_ORDER),
    DCP: {"moderate", "high", "very_high"}, RG: {"moderate", "high", "very_high"},
    DBM: {"high", "very_high"}, INF: {"high", "very_high"},
}
NEED_FIT = {  # rulebook primary needs -> fit (0-3)
    "everyday": {FR: 3, MB: 2.5, PG: 2.5, UPI: 1.5, PP: 1, MIL: 1},
    "groceries": {MB: 3, PP: 2, FR: 1.5, MIL: 1, PG: 1},
    "online_shopping": {MIL: 3, PP: 2.5, MB: 2, PG: 1},
    "dining": {DCP: 3, PP: 2, MIL: 1.5},
    "travel": {RG: 3, DBM: 2, DCP: 1.5, PP: 0.5},
    "upi": {UPI: 3, PG: 2.5, PP: 2},
    "premium": {DBM: 3, INF: 3, RG: 1.5, DCP: 1},
}
REWARD_FIT = {
    "cashback": {MIL: 1.5, PG: 1, PP: 1, MB: 0.3},
    "points": {MB: 1, RG: 1, DCP: 1, DBM: 1, FR: 0.5},
    "personalised": {PP: 2.5},
    "lifestyle": {DCP: 1.5, RG: 1, DBM: 1},
    "simple": {FR: 1.5, PG: 1.5},
}
FOLLOW_UPS = {
    "everyday": ["upi_must", "reward"], "groceries": ["upi_must", "reward"],
    "online_shopping": ["upi_must", "reward"], "dining": ["upi_must"], "travel": ["travel_scope", "travel_freq"],
    "upi": [], "premium": ["travel_scope", "infinia_invite"],
}
MUST_SAY = {
    FR: "Simple entry-level card earning CashPoints.",
    MB: "CashPoints are not direct cashback: explain their redemption value.",
    MIL: "Quote merchant list, cashback rates and caps only from the knowledge base.",
    PG: "Lifetime-free only under the current campaign (till 31 Dec 2026), bank confirms. Not issued to existing HDFC or former PIXEL cardholders.",
    PP: "You choose reward packs. Lifetime-free only under the current campaign, bank confirms. Not issued to existing HDFC or former PIXEL cardholders.",
    UPI: "For merchant QR payments only, not person-to-person transfers. Usually issued alongside your primary HDFC card.",
    DCP: "Diners network acceptance varies. Lounge visits need spend qualification.",
    RG: "Lounge visits need sixty thousand rupees spend in the preceding quarter. Forex markup two percent.",
    DBM: "Premium fee ten thousand rupees plus GST. Diners acceptance varies. Forex markup two percent.",
    INF: "Invitation only; the bank confirms the invitation and approval.",
}
OPTIONAL_BUDGET = 7   # optional "could change the answer" questions only while fewer than 7 asked
MAX_QUESTIONS = 13
NULLS = {"null", "none", "unknown", "n/a", "na", "not_given", "not_known", "unsure"}

# A field is only accepted if the engine just asked for it, or the customer's own words mention it.
# Stops the LLM from inventing answers (e.g. "no HDFC card") that would skip eligibility questions.
EVIDENCE = {
    "upi_must": r"upi|qr|scan|यूपीआई|क्यूआर|स्कैन",
    "has_hdfc": r"hdfc|एचडीएफसी|millennia|regalia|freedom|money ?back|pixel|infinia|diners|first (credit )?card|"
                r"no (credit )?card|never had|don'?t have (a|any)|pehla card|koi card nahi|पहला कार्ड|कोई कार्ड नहीं",
    "prior_pixel": r"pixel|पिक्सेल|पिक्सल|first (credit )?card|no (credit )?card|never had|pehla card|koi card nahi|पहला कार्ड",
    "fee": r"fee|free|charge|annual|cost|afford|cheap|expensive|फीस|शुल्क|मुफ्त|फ्री|muft|paisa|पैसे",
    "income": r"earn|salary|income|ctc|package|kama|tankhwa|कमा|सैलरी|वेतन|आय|तनख्वाह",
    "premium_ok": r"fee|premium|10,?000|ten thousand|das hazaar|दस हज़ार|lounge|worth|expensive|afford",
    "infinia_invite": r"infinia|invit|इनफिनिया|इन्फिनिया|निमंत्रण|इनवाइट",
    "debt_stress": r"debt|loan|emi|dues|repay|karz|qarz|कर्ज|क़र्ज़|struggl|pay off|outstanding|बकाया",
    "travel_scope": r"abroad|international|foreign|overseas|domestic|india|videsh|विदेश|bahar|बाहर|within|देश",
    "travel_freq": r"month|year|week|often|frequent|rare|occasional|times|once|twice|baar|बार|saal|साल|mahin|महीन",
    "reward": r"cash ?back|point|reward|choose|pick|simple|basic|lounge|lifestyle|privilege|कैशबैक|पॉइंट|रिवॉर्ड",
    "digital_first": r"app|mobile|digital|phone|ऐप|मोबाइल",
    "age": r"\b\d{2}\b|\bage\b|years|year old|saal|umar|उम्र|साल",
    "employment": r"salar|job|employ|self|business|freelanc|consult|naukri|नौकरी|व्यापार|बिज़नेस|work",
    "govt_employee": r"government|govt|sarkari|सरकारी|psu|private|pvt|mnc|company|प्राइवेट",
}


L, R_ = r"(?<![\w\u0900-\u097F])", r"(?![\w\u0900-\u097F])"  # word edges that also work for Devanagari
YES = (r"^\W*(yes|yeah|yep|yup|haan|han|ha|ji haan|ji|sure|of course|correct|right|definitely|absolutely|"
       r"i (already )?(do|have|did|hold|own|use)(?!\s*(not|n'?t|never)\b)|already|हाँ|हां|जी|जी हाँ|बिल्कुल|ज़रूर|जरूर)(?!\W*(nahi|nahin|no\b|not\b|नहीं|नही))" + R_)
CARD_WORDS = r"hdfc|millennia|regalia|freedom|money ?back|pixel|diners|infinia|एचडीएफसी"
HAS_HDFC_YES = rf"\b(already|i|we) (have|hold|own|use|got)\b.*\b({CARD_WORDS})|\b({CARD_WORDS})\b.*\b(card )?(hai|है)\b"
HAS_HDFC_YES += rf"|(mere paas|mere pas|मेरे पास|हमारे पास)\W.{{0,40}}({CARD_WORDS.replace('pixel|', '').replace('infinia|', '')})"
NO = L + r"(no|nope|nah|nahi|nahin|never|don'?t|do not|haven'?t|have not|didn'?t|not really|नहीं|नही|कभी नहीं|ना)" + R_
NO_CARD_EVER = (r"never had (a|any) (credit )?card|first (credit )?card|no credit card|don'?t have (a|any) (credit )?card|"
                r"pehla card|koi card nahi|पहला कार्ड|कोई (भी )?(क्रेडिट )?कार्ड नहीं")
PRIOR_PIXEL_YES = (r"(had|held|used|closed|cancel\w*|surrender\w*|tha|thi|था|थी|लिया था)\W+(\w+\W+){0,5}(pixel|पिक्सेल|पिक्सल)|"
                   r"(pixel|पिक्सेल|पिक्सल)\W+(\w+\W+){0,6}(had|held|closed|cancel\w*|surrender\w*|tha|thi|था|थी|बंद)")
PRIOR_PIXEL_NO = (r"(never|not|n'?t|nahi|नहीं)\W+(\w+\W+){0,3}(had|held|used|liya|लिया)\W+(\w+\W+){0,3}(pixel|पिक्सेल)|"
                  r"(never|kabhi|कभी)\b.{0,40}(pixel|पिक्सेल|पिक्सल).{0,30}(nahi|नहीं|नही)|"
                  r"(pixel|पिक्सेल|पिक्सल).{0,30}(nahi|नहीं|नही)\W*(liya|rakha|raha|tha|लिया|रखा|रहा|था)")
YES_NO_SLOTS = ("upi_must", "has_hdfc", "prior_pixel", "premium_ok", "infinia_invite", "digital_first", "debt_stress")


NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "a": 1, "an": 1, "half": 0.5,
    "ek": 1, "do": 2, "teen": 3, "char": 4, "paanch": 5, "das": 10, "pandrah": 15, "bees": 20, "pachees": 25,
    "tees": 30, "chalees": 40, "pachaas": 50, "saath": 60, "sattar": 70, "assi": 80, "nabbe": 90,
    "dedh": 1.5, "dhai": 2.5, "एक": 1, "दो": 2, "तीन": 3, "पाँच": 5, "दस": 10, "पंद्रह": 15, "बीस": 20,
    "पच्चीस": 25, "तीस": 30, "चालीस": 40, "पचास": 50, "साठ": 60, "सत्तर": 70, "अस्सी": 80, "डेढ़": 1.5, "ढाई": 2.5,
}
SCALE = {"k": 1e3, "thousand": 1e3, "hazaar": 1e3, "hazar": 1e3, "हज़ार": 1e3, "हजार": 1e3,
         "million": 1e6, "millions": 1e6, "mn": 1e6, "billion": 1e9,
         "lpa": 1e5, "crore": 1e7, "cr": 1e7, "करोड़": 1e7,
         "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5, "लाख": 1e5, "l": 1e5}
# Hindi numbers 1-99, Devanagari and the common Roman spellings ("painsath saal", "पैंसठ साल")
_HI = ("एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस इक्कीस बाईस "
       "तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस "
       "उनतालीस चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन "
       "तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर "
       "सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी अस्सी इक्यासी बयासी तिरासी "
       "चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे सत्तानवे "
       "अट्ठानवे निन्यानवे").split()
_HI_ROMAN = ("ek do teen char paanch chhe saat aath nau das gyarah barah terah chaudah pandrah solah satrah atharah "
             "unnis bees ikkis bais teis chaubis pachchis chhabbis sattais atthais untis tees iktis battis taintis "
             "chautis paintis chhattis saintis adtis untalis chalis iktalis bayalis taintalis chauvalis paintalis "
             "chhiyalis saintalis adtalis unchas pachas ikyavan baavan tirpan chauvan pachpan chhappan sattavan "
             "atthavan unsath saath iksath baasath tirsath chaunsath painsath chhiyasath sadsath adsath unhattar "
             "sattar ikhattar bahattar tihattar chauhattar pachhattar chhihattar satahattar athahattar unyasi assi "
             "ikyasi bayasi tirasi chaurasi pachasi chhiyasi sattasi atthasi navasi nabbe ikyanve baanve tiranve "
             "chauranve pachanve chhiyanve sattanve atthanve ninyanve").split()
for _n, (_d, _r) in enumerate(zip(_HI, _HI_ROMAN), start=1):
    NUM_WORDS.setdefault(unicodedata.normalize("NFC", _d), _n)
    NUM_WORDS.setdefault(_r, _n)
NUM_WORDS.update({unicodedata.normalize("NFC", k): v for k, v in {
    "अठाईस": 28, "अट्ठाइस": 28, "उन्तीस": 29, "इकत्तीस": 31, "बत्तिस": 32, "तेंतीस": 33, "तैंतिस": 33, "चौंतिस": 34,
    "पैंतिस": 35, "छत्तिस": 36, "सैंतिस": 37, "अड़तिस": 38, "उन्तालीस": 39, "इकतालिस": 41, "बयालिस": 42,
    "पैंतालिस": 45, "सैंतालिस": 47, "अड़तालिस": 48, "उनपचास": 49, "चव्वन": 54, "छप्पन": 56, "सत्तावन": 57,
    "अठावन": 58, "इकसठ": 61, "बासठ": 62, "चौसठ": 64, "पैसठ": 65, "छियासठ": 66, "सड़सठ": 67, "अढ़सठ": 68,
    "उन्हत्तर": 69, "चौबिस": 24, "पच्चिस": 25, "छब्बिस": 26, "सत्ताइस": 27, "इक्कीस": 21, "बाइस": 22, "तेइस": 23,
    "athais": 28, "atthaees": 28, "unatees": 29, "tees": 30, "chhabees": 26, "sattaees": 27, "chaubees": 24,
    "pachchees": 25, "battees": 32, "paintalis": 45, "chhappan": 56}.items()})
NUM_WORDS.update({"पांच": 5, "छः": 6, "छे": 6, "panch": 5, "chhah": 6, "chaar": 4, "gyaarah": 11, "baarah": 12,
                  "pachis": 25, "pachees": 25, "chaalis": 40, "chalees": 40, "pachaas": 50, "pachpan": 55,
                  "paintees": 35, "painsath": 65, "saath": 60, "sattar": 70, "assi": 80, "nabbe": 90})


def parse_amount(text: str, minimum: float = 1000) -> float | None:
    """Rupee amount in English / Hinglish / Hindi words or digits: '40k', 'forty thousand',
    '1.5 lakh', 'one and a half lakh', 'two lakh fifty thousand', 'bees hazaar', 'डेढ़ लाख', '35,000'."""
    toks = re.findall(r"\d[\d,]*(?:\.\d+)?|[^\s\d,.;:!?+\-()/।]+", unicodedata.normalize("NFC", (text or "").lower()))
    total, cur = 0.0, None
    for i, t in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        if re.match(r"\d", t):
            cur = (cur or 0) + float(t.replace(",", ""))
        elif t in ("a", "an"):
            if nxt in SCALE:
                cur = (cur or 0) + 1
        elif t == "and":
            continue
        elif t in ("hundred", "sau", "सौ") and cur is not None:
            cur *= 100
        elif t in NUM_WORDS:
            cur = (cur or 0) + NUM_WORDS[t]
        elif t in SCALE and (cur is not None or total):
            total += (cur if cur is not None else 1) * SCALE[t]
            cur = None
        else:
            if total or (cur or 0) >= minimum:
                break
            cur = None
    amount = total + (cur or 0) if total else cur
    return amount if amount and amount >= minimum else None


SPEND_WORDS = r"spend|spent|kharch|खर्च|card|pay|bill|shop|purchase|use"
INCOME_WORDS = r"salary|income|earn|kamai|kamat|take.?home|in.?hand|ctc|package|itr|tax return|सैलरी|तनख्वाह|वेतन|आय|कमाई|आमदनी|कमाता"


def pick_amount(text: str, slot: str) -> float | None:
    """'My salary is 1.75 lakh and I spend about 15,000 on cards' -> 15,000 for spend, 1.75 lakh for income."""
    parts = [c for c in re.split(r",\s|;|\.\s|\band\b|\baur\b|\bbut\b|\bwhile\b|और|लेकिन|पर मैं|par main", text or "", flags=re.I)
             if parse_amount(c)]
    if len(parts) > 1:
        want, avoid = (SPEND_WORDS, INCOME_WORDS) if slot == "spend" else (INCOME_WORDS, SPEND_WORDS)
        best = [c for c in parts if re.search(want, c, re.I) and not re.search(avoid, c, re.I)]
        if best:
            return parse_amount(best[0])
    return parse_amount(text)


def income_only(text: str) -> bool:
    """The amounts in this message are about salary / income, none about spending."""
    parts = [c for c in re.split(r",\s|;|\.\s|\band\b|\baur\b|\bbut\b|और|लेकिन", text or "", flags=re.I) if parse_amount(c)]
    return bool(parts) and all(re.search(INCOME_WORDS, c, re.I) and not re.search(SPEND_WORDS, c, re.I) for c in parts)


def fee_from_amount(text: str) -> str | None:
    """'do hazaar paanch sau tak' -> mid. Fee bands: up to ~1,000 low, up to ~2,500 mid, more premium."""
    amt = parse_amount(text, minimum=1)
    if amt is None or amt < 100:
        return None
    return "low" if amt <= 1500 else "mid" if amt <= 5000 else "premium"


def amount_band(amount: float, kind: str) -> str:
    if kind == "spend":
        return ("very_low" if amount < 10000 else "low" if amount < 25000 else "moderate" if amount < 50000
                else "high" if amount < 100000 else "very_high")
    edges = [(12000, "below_12k"), (20000, "12k_20k"), (25000, "20k_25k"), (35000, "25k_35k"), (50000, "35k_50k"),
             (100000, "50k_1l"), (150000, "1l_1_5l"), (250000, "1_5l_2_5l")]
    return next((band for edge, band in edges if amount < edge), "above_2_5l")


ANNUAL = r"year|annual|annum|\bitr\b|\bp\.?a\b|\blpa\b|ctc|package|saal|साल|सालाना"


def monthly_income(amount: float, text: str, employment: str | None) -> float:
    """Self-employed income is asked per year (ITR); 'per annum', 'CTC', 'LPA' also mean yearly."""
    yearly = employment == "self_employed" or re.search(ANNUAL, text or "", re.I) or (
        amount >= 600000 and not re.search(r"month|mahin|महीन", text or "", re.I))
    return amount / 12 if yearly else amount


def parse_age(text: str) -> str | None:
    t = unicodedata.normalize("NFC", (text or "").lower())
    m = re.search(r"\b(1[5-9]|[2-9]\d)\b", t)
    age = int(m.group(1)) if m else None
    if age is None:
        words = [NUM_WORDS[w] for w in re.findall(r"[^\s\d,.;:!?()\-।]+", t) if w in NUM_WORDS and NUM_WORDS[w] >= 1 and w not in ("a", "an")]
        age = int(sum(words[:2])) if words and 15 <= sum(words[:2]) < 100 else None
    if age is None:
        return None
    return ("under_21" if age < 21 else "21_40" if age <= 40 else "41_60" if age <= 60
            else "61_65" if age <= 65 else "over_65")


CHOICES = {  # checked in order; first match wins
    "need": [("premium", r"premium|luxury|concierge|golf|लग्ज़री|प्रीमियम"),
             ("travel", r"travel|flight|hotel|trip|yatra|safar|यात्रा|ट्रैवल|सफ़र|सफर|फ्लाइट|होटल"),
             ("dining", r"dining|restaurant|food|swiggy|zomato|movie|khana|खाना|खाने|रेस्टोरेंट|फ़िल्म|फिल्म|मूवी"),
             ("online_shopping", r"online|amazon|flipkart|myntra|ऑनलाइन|e-?commerce"),
             ("groceries", r"grocer|supermarket|kirana|किराना|किराने|ग्रोसरी|household|घर का सामान|घरेलू सामान"),
             ("upi", r"\bupi\b|\bqr\b|scan|यूपीआई|स्कैन"),
             ("everyday", r"everyday|every day|daily|fuel|petrol|bill|recharge|rozmarra|रोज़|रोज|पेट्रोल|बिल|रिचार्ज")],
    "fee": [("low", r"(don'?t|do not|not|no|never|avoid)\W+(\w+\W+){0,3}(high|premium|expensive|big|much)"),
            ("ltf", r"lifetime|life time|no (annual |joining )?fee|zero fee|free of cost|without (any )?fee|फ्री|कोई (भी )?(सालाना |वार्षिक )?फ़?फीस नहीं|फ़ीस नहीं|muft|मुफ्त|लाइफटाइम"),
            ("premium", r"premium|10,?000|ten thousand|das hazaa?r|any fee|high(er)? fee|don'?t mind (paying|the fee)|प्रीमियम|दस हज़ार|दस हजार"),
            ("mid", r"2,?500|two and a half|two thousand|dhai|ढाई|\bmid\b|medium"),
            ("low", r"\blow\b|1,?000|one thousand|small|minimal|cheap|nominal|hazaa?r|हज़ार|kam|कम|500|five hundred")],
    "reward": [("personalised", r"choose|pick|custom|categor|own|personal|pack|अपनी पसंद|चुन|कैटेगरी|श्रेणी|मर्चेंट|पैक|apni pasand|chun"),
               ("cashback", r"cash ?back|कैशबैक|savings|discount"),
               ("points", r"point|पॉइंट|प्वाइंट"),
               ("lifestyle", r"lounge|lifestyle|privilege|experience|perk|membership|लाउंज|लाइफस्टाइल|प्रिविलेज|मेंबरशिप|सदस्यता"),
               ("simple", r"simple|basic|no.?fuss|anything|any is fine|doesn'?t matter|फ़र्क नहीं|फर्क नहीं|परवाह नहीं|आसान|सरल|सिंपल|कोई भी"),
               ("points", r"reward|रिवॉर्ड")],
    "travel_scope": [("international", r"abroad|international|foreign|overseas|अंतरराष्ट्रीय|अंतर्राष्ट्रीय|इंटरनेशनल|बाहर|videsh|विदेश|bahar|both"),
                     ("domestic", r"india|domestic|within|भारत|घरेलू|डोमेस्टिक|desh|देश|local")],
    "employment": [("self_employed", r"self|business|own (firm|company|shop|practice|clinic)|freelanc|consult|shop|dukaan|vyapar|"
                                     r"व्यापार|बिज़नेस|बिजनेस|व्यवसाय|खुद का|अपना (काम|कारोबार)|सेल्फ|स्वरोजगार|दुकान|professional|practice|entrepreneur"),
                   ("salaried", r"salar|job|employ|work(ing)? (at|for|in|with)|naukri|नौकरी|service|company|"
                                r"government|govt|sarkari|सरकारी|corporate|mnc|private|सैलरी|नौकरी|वेतन|कंपनी|कर्मचारी|प्राइवेट|ऑफिस|दफ्तर|सरकार")],
    "govt_employee": [(True, r"government|govt|sarkari|सरकारी|psu|public sector|central|state|गवर्नमेंट|सरकार"),
                      (False, r"private|pvt|mnc|company|corporate|निजी|कंपनी|प्राइवेट|startup")],
    "travel_freq": [("frequent", r"every (month|week)|monthly|weekly|almost every|frequent|very often|har mahin|हर महीने|हर हफ्ते|all the time|a lot"),
                    ("regular", r"few months|every (two|three|four|2|3|4)|quarter|regular|four|five|six|3.?4|4.?5|often|कुछ महीने|हर (दो|तीन)|दो.?तीन महीने|दो या तीन|अक्सर"),
                    ("occasional", r"once|twice|rare|occasional|1.?2|one or two|sometimes|कभी.?कभी|एक या दो बार|kabhi|saal mein|साल में")],
}


def parse_answer(slot: str, text: str, employment: str | None = None):
    """Deterministic parse of an answer to the engine's own question (None if unclear)."""
    if slot == "spend":
        if income_only(text):
            return None  # "my salary is 45,000" answers income, not spend
        if re.search(r"\bfees?\b|फ़?फीस|फ़ीस|joining|annual fee|सालाना फ|वार्षिक", text, re.I) and not re.search(SPEND_WORDS, text, re.I):
            return None  # "fee up to 1,000" answers the fee question, not spend
        amt = pick_amount(text, "spend")
        return amount_band(amt, slot) if amt else None
    if slot == "income":
        amt = pick_amount(text, "income")
        return amount_band(monthly_income(amt, text, employment), "income") if amt else None
    if slot == "age":
        return parse_age(text)
    if slot == "fee" and not re.search(CHOICES["fee"][1][1], text or "", re.I):  # an amount beats keywords
        band = fee_from_amount(text)
        if band:
            return band
    for value, pattern in CHOICES.get(slot, []):
        if re.search(pattern, text or "", re.I):
            return value
    return None


def auto_fill(p: "Profile", customer_text: str) -> list[str]:
    """Deterministic capture of clear yes/no answers to the question the engine just asked,
    so the flow never depends on the LLM remembering to call the tool. Returns filled slots."""
    filled, text = [], (customer_text or "").strip().lower()
    if re.search(NO_CARD_EVER, text, re.I):
        for slot in ("has_hdfc", "prior_pixel"):
            if getattr(p, slot) is None:
                setattr(p, slot, False)
                filled.append(slot)
    if p.prior_pixel is None and re.search(PRIOR_PIXEL_NO, text, re.I):
        p.prior_pixel = False
        filled.append("prior_pixel")
    non_pixel = CARD_WORDS.replace("pixel|", "").replace("infinia|", "")  # "no INFINIA invitation" is not "no HDFC card"
    if p.has_hdfc is None and re.search(rf"\b(don'?t|do not|never|no) (have|had|held|hold)? ?(a |any )?({non_pixel})", text, re.I):
        p.has_hdfc = False
        filled.append("has_hdfc")
    if p.has_hdfc is None and re.search(HAS_HDFC_YES, text, re.I) and not re.search(NO, text, re.I):
        p.has_hdfc = True
        filled.append("has_hdfc")
    # "I had a PIXEL Go card but closed it" = former PIXEL holder, even if a later answer says "no"
    if p.prior_pixel is not True and re.search(PRIOR_PIXEL_YES, text, re.I) and not re.search(PRIOR_PIXEL_NO, text, re.I):
        p.prior_pixel = True
        filled.append("prior_pixel")
    if p.need is None:  # the main need is often volunteered before it is asked
        v = parse_answer("need", text)
        if v is not None:
            p.need = v
            filled.append("need")
    last = p.asked[-1] if p.asked else None
    if last == "prior_pixel" and p.prior_pixel is True:
        return filled
    if last == "has_hdfc" and p.has_hdfc is None and re.search(r"pixel|पिक्सेल|पिक्सल|infinia|invit|इनफिनिया|आमंत्रण", text, re.I) and \
            not re.search(r"millennia|regalia|freedom|money ?back|diners", text, re.I):
        return filled  # they answered about PIXEL, not about holding an HDFC card now
    if last in YES_NO_SLOTS and getattr(p, last) is None:
        yes, no = bool(re.search(YES, text, re.I)), bool(re.search(NO, text, re.I))
        if yes != no and "not sure" not in text and "maybe" not in text:
            setattr(p, last, yes)
            filled.append(last)
    if last == "spend" and p.spend is None and p.income is None and income_only(text):
        v = parse_answer("income", text, p.employment)
        if v is not None:
            p.income = v
            filled.append("income")
    if last in YES_NO_SLOTS:
        pass
    elif last in CHOICES or last in ("spend", "income", "age"):
        if getattr(p, last) is None:
            v = parse_answer(last, text, p.employment)
            if v is not None:
                setattr(p, last, v)
                filled.append(last)
    return filled


NEED_WORDS = (r"everyday|daily|fuel|petrol|bill|recharge|grocer|supermarket|kirana|household|online|amazon|flipkart|myntra|"
              r"shopping|dining|restaurant|food|swiggy|zomato|movie|travel|flight|hotel|trip|upi|qr|scan|premium|luxury|"
              r"lounge|golf|concierge|rozmarra|khana|ghar|रोज़|रोज|किराना|किराने|घर|ऑनलाइन|शॉपिंग|खाना|खाने|रेस्टोरेंट|"
              r"फ़िल्म|फिल्म|मूवी|यात्रा|ट्रैवल|सफ़र|फ्लाइट|होटल|यूपीआई|स्कैन|प्रीमियम|लग्ज़री|पेट्रोल|बिल|रिचार्ज")


def has_evidence(slot: str, customer_text: str, last_asked: str | None) -> bool:
    if slot == "need":
        return bool(re.search(NEED_WORDS, customer_text or "", re.I))
    if slot == "spend" or slot == last_asked or slot not in EVIDENCE:
        return True
    return bool(re.search(EVIDENCE[slot], customer_text or "", re.I))    # hard ceiling observed in tests (basics + follow-ups + prerequisites)


@dataclass
class Profile:
    need: str | None = None
    spend: str | None = None
    reward: str | None = None
    fee: str | None = None
    travel_scope: str | None = None
    travel_freq: str | None = None
    income: str | None = None
    upi_must: bool | None = None
    has_hdfc: bool | None = None
    prior_pixel: bool | None = None
    digital_first: bool | None = None
    premium_ok: bool | None = None
    infinia_invite: bool | None = None
    debt_stress: bool | None = None
    age: str | None = None
    employment: str | None = None
    govt_employee: bool | None = None
    asked: list[str] = field(default_factory=list)

    def update(self, **values) -> list[str]:
        """Set known fields; returns a list of rejected (field=value) pairs."""
        bad = []
        for k, v in values.items():
            if v is None or str(v).strip().lower() in NULLS | {""}:
                continue
            if k not in VALUES:
                bad.append(f"{k}={v}")
                continue
            if isinstance(VALUES[k][0], bool):
                v = v if isinstance(v, bool) else str(v).strip().lower() in ("true", "yes", "y", "1", "haan", "han")
            else:
                v = str(v).strip().lower().replace(" ", "_").replace("-", "_")
                if v not in VALUES[k]:
                    bad.append(f"{k}={v}")
                    continue
            setattr(self, k, v)
        return bad


# ---------- scoring and gates ----------
def score(card: str, p: Profile) -> float:
    s = NEED_FIT.get(p.need or "", {}).get(card, 0.0) * 2
    if p.spend:
        s += 1.0 if p.spend in SPEND_FIT[card] else -1.5
    if p.reward:
        s += REWARD_FIT[p.reward].get(card, 0.0)
    if p.need in ("travel", "premium"):
        intl, freq = p.travel_scope == "international", p.travel_freq
        if card == DBM:
            s += (3.0 if intl and freq == "frequent" else 1.5 if intl and freq == "regular" else 0.5 if intl else -1.0)
            s += (2.0 if p.fee == "premium" else 0) + (1.0 if p.premium_ok else 0)
        if card == RG:
            s += 1.5 if freq in ("regular", "frequent") else 0.0
            s += 1.0 if intl else 0.0          # 2% forex vs 3.5%
        if card == DCP:
            s += 1.5 if freq == "occasional" else -0.5
            s -= 1.0 if intl and freq in ("regular", "frequent") else 0.0  # 3.5% forex
    if p.digital_first and card in (PG, PP):
        s += 1.0
    if p.upi_must and card in UPI_CAPABLE:
        s += 1.5
    if p.infinia_invite and card == INF:
        s += 3.0
    if p.fee == "ltf" and card in LTF_CAMPAIGN:
        s += 1.0
    s -= FEE[card] / 20000  # tiny tie-break towards the lower fee
    return s


def fee_ok(card: str, p: Profile) -> bool:
    if not p.fee:
        return True
    return card in LTF_CAMPAIGN if p.fee == "ltf" else FEE[card] <= FEE_CAP[p.fee]


def blocked(card: str, p: Profile, relax_fee: bool = False) -> str | None:
    """Reason the card can't be recommended, or None. Unknown facts never block."""
    if not relax_fee and not fee_ok(card, p):
        return "not lifetime-free" if p.fee == "ltf" else "fee above the customer's limit"
    if card in (PG, PP) and (p.has_hdfc or p.prior_pixel):
        return "PIXEL is not issued to existing HDFC or former PIXEL cardholders"
    if card == UPI and p.has_hdfc is False:
        return "UPI RuPay needs an existing HDFC credit card"
    if card == UPI and p.need and p.need not in ("upi", "everyday", "groceries") and not p.upi_must:
        return "UPI RuPay is only for customers who want UPI payments"
    if card == INF and not p.infinia_invite:
        return "INFINIA is invitation-only"
    if card == DBM:
        if p.fee and p.fee != "premium":
            return "customer did not choose a premium fee"
        if p.need not in ("travel", "premium"):
            return "premium card without a premium travel/lifestyle need"
        if p.premium_ok is False:
            return "customer does not accept the premium fee"
        if p.spend and p.spend not in ("high", "very_high"):
            return "spend too low for a premium card"
        if p.need == "travel" and p.travel_scope == "domestic":
            return "Black Metal is for international travel"
    why = eligibility(card, p)
    if why:
        return why
    if card == RG and p.need not in ("travel", "premium", "dining") and p.reward != "lifestyle":
        return "Regalia Gold is for travel and lifestyle needs"
    return None


def min_income(card: str, p: Profile) -> str | None:
    if card not in NEEDS_ELIGIBILITY:
        return None
    if card == RG and p.employment == "salaried" and p.govt_employee:
        return "1l_1_5l"
    if p.employment == "self_employed":
        return SELF_EMPLOYED_MIN[card]
    if p.employment == "salaried":
        return SALARIED_MIN[card]
    return min(SALARIED_MIN[card], SELF_EMPLOYED_MIN[card], key=INCOME_ORDER.index)  # unknown: lenient


def eligibility(card: str, p: Profile) -> str | None:
    """Published preliminary eligibility: age, employment type, income. Unknown facts never block."""
    if card not in NEEDS_ELIGIBILITY:
        return None
    if p.age in ("under_21", "over_65"):
        return "outside the 21 to 65 age range"
    if p.age == "61_65" and p.employment == "salaried":
        return "salaried applicants must be 21 to 60"
    if card == MIL and p.age and p.age != "21_40":
        return "Millennia is for ages 21 to 40"
    need = min_income(card, p)
    if p.income and INCOME_ORDER.index(p.income) < INCOME_ORDER.index(need):
        if card == RG and p.employment == "salaried" and p.govt_employee is None and p.income == "1l_1_5l":
            return None  # could qualify as a government employee: ask first
        return "below published income eligibility"
    return None


def prerequisites(card: str, p: Profile) -> list[str]:
    """Facts that must be known before this card can be recommended."""
    req = []
    if card in (PG, PP):
        req.append("has_hdfc")
        if p.has_hdfc is False:
            req.append("prior_pixel")
    if card == UPI:
        req.append("has_hdfc")
    if card == DBM:
        req += ["premium_ok", "infinia_invite"]
    if card in NEEDS_ELIGIBILITY:
        req += ["age", "employment", "income"]
        if card == RG and p.employment == "salaried" and p.income == "1l_1_5l":
            req.append("govt_employee")
    if card == INF:
        req.append("infinia_invite")
    return [r for r in req if getattr(p, r) is None]


def serves(card: str, p: Profile) -> bool:
    """Does the card serve the customer's primary need (rulebook primary need / segment)?"""
    return NEED_FIT.get(p.need or "", {}).get(card, 0) >= 1


def ranked(p: Profile, relax_fee: bool = False) -> list[str]:
    """Open cards, best first.
    Tiers: (1) serves the need and does UPI when UPI is a must, (2) serves the need,
    (3) does UPI when it is a must, (4) the rest. Score orders cards inside a tier."""
    def tier(c: str) -> int:
        upi_ok = not p.upi_must or c in UPI_CAPABLE
        return 0 if serves(c, p) and upi_ok else 1 if serves(c, p) else 2 if upi_ok else 3
    open_cards = [c for c in CARDS if not blocked(c, p, relax_fee)]
    return sorted(open_cards, key=lambda c: (tier(c), -score(c, p)))


def ranked_relaxed(p: Profile) -> tuple[list[str], bool]:
    """ranked(), but if nothing fits the fee limit, loosen it one step at a time."""
    r = ranked(p)
    if r or not p.fee:
        return r, False
    original = p.fee
    try:
        for looser in VALUES["fee"][VALUES["fee"].index(original) + 1:]:
            p.fee = looser
            r = ranked(p)
            if r:
                return r, True
    finally:
        p.fee = original
    return [], False


def _could_change_winner(slot: str, p: Profile, top: str) -> bool:
    for v in VALUES[slot]:
        trial = Profile(**{k: getattr(p, k) for k in VALUES}, asked=list(p.asked))
        setattr(trial, slot, v)
        r = ranked(trial)
        if r and r[0] != top:
            return True
    return False


def no_card_reason(p: Profile) -> str:
    if p.age == "under_21":
        return ("Not eligible yet: HDFC Bank's minimum age is 21 for EVERY credit card, not only PIXEL. Say plainly that "
                "no HDFC credit card is available before 21, mention an add-on card on a parent's HDFC credit card as an "
                "option (bank confirms), and offer to talk again after their 21st birthday. If they ask about any other "
                "card, the answer is still no: say it in one short line and close politely, do not repeat the explanation.")
    if p.age == "over_65" or (p.age == "61_65" and p.employment == "salaried"):
        return ("Outside the published age range (salaried 21 to 60, self-employed 21 to 65). Say so kindly; an add-on "
                "card on a family member's HDFC card may be possible, the bank confirms. Offer an advisor callback.")
    if p.income and not p.has_hdfc and not p.prior_pixel:
        return ("Income is below the published minimum for the cards that fit. Say so honestly and mention that PIXEL "
                "Play has a fixed-deposit-backed option with separate eligibility, which the bank confirms. Offer an "
                "advisor callback.")
    return ("No card fits the stated requirements. Say so honestly and offer a callback with an advisor. If they ask "
            "again, answer in one short line and close politely; never invent another card.")


def next_step(p: Profile) -> dict:
    """Either {"action": "ask", "slot", "question"} or {"action": "recommend", ...} or a stop."""
    def ask(slot: str) -> dict:
        if slot not in p.asked:
            p.asked.append(slot)
        q = QUESTIONS[slot]
        if slot == "income":
            q = {"salaried": "To check basic eligibility, roughly what is your net monthly salary?",
                 "self_employed": "To check basic eligibility, roughly what is your yearly income as per your last ITR?"
                 }.get(p.employment or "", q)
        return {"action": "ask", "slot": slot, "question": q}

    if p.debt_stress:
        return {"action": "stop", "reason": "Customer is struggling with existing debt: do not recommend a new card. "
                "Be empathetic, suggest speaking to the bank about repayment options, and end politely."}

    budget_left = len(p.asked) < OPTIONAL_BUDGET
    order = ["need", "spend"] + FOLLOW_UPS.get(p.need or "", []) + ["fee"]
    for slot in order:
        if getattr(p, slot) is None:
            return ask(slot)

    relaxed = False
    for _ in range(12):  # each loop either asks, recommends, or learns a blocking fact
        r, relaxed = ranked_relaxed(p)
        if not r:
            return {"action": "stop", "reason": no_card_reason(p)}
        top = r[0]
        missing = prerequisites(top, p)
        if missing:  # prerequisites are always asked, whatever the question budget
            return ask(missing[0])
        for slot in ("reward", "digital_first", "travel_freq", "premium_ok"):
            if (getattr(p, slot) is None and budget_left and slot not in p.asked
                    and _could_change_winner(slot, p, top)):
                return ask(slot)
        break

    alt = next((c for c in r[1:] if not prerequisites(c, p)), r[1] if len(r) > 1 else None)
    trade_off = None
    if not serves(top, p) and p.fee and p.fee != "premium":
        # nothing within the fee limit serves the main need: show the honest trade-off
        trial = Profile(**{k: getattr(p, k) for k in VALUES})
        trial.fee = "premium"
        trade_off = next((c for c in ranked(trial) if serves(c, trial)), None)
    return {
        "action": "recommend",
        "card": top,
        "alternative": alt,
        "fee_relaxed": relaxed,
        "reasons": reasons(top, p),
        "must_say": MUST_SAY[top] + (" UPI works on its RuPay variant." if p.upi_must and top in (PG, PP) else "")
        + (" UPI RuPay can be added later alongside this card through the bank." if p.upi_must and top not in UPI_CAPABLE else ""),
        "trade_off": trade_off,
        "relaxed_note": ("No card meets the exact fee preference (for example, no verified lifetime-free option "
                         "for this customer). Say so honestly; this is the closest low-cost fit.") if relaxed else "",
    }


def reasons(card: str, p: Profile) -> list[str]:
    out = []
    need_txt = {"everyday": "everyday spending", "groceries": "groceries and household spending",
                "online_shopping": "online shopping", "dining": "dining and entertainment", "travel": "travel",
                "upi": "UPI QR payments", "premium": "premium lifestyle"}
    if p.need and NEED_FIT[p.need].get(card, 0) >= 2:
        out.append(f"built for {need_txt[p.need]}")
    if p.reward and REWARD_FIT[p.reward].get(card, 0) >= 1:
        out.append(f"matches the {p.reward} reward preference")
    if p.need in ("travel", "premium") and p.travel_scope == "international" and card in FOREX:
        out.append("lower two percent forex markup for international spends")
    if p.upi_must and card in UPI_CAPABLE:
        out.append("works with UPI")
    if p.fee == "ltf" and card in LTF_CAMPAIGN:
        out.append("lifetime-free under the current campaign, if the bank confirms")
    elif p.fee:
        out.append(f"fee {FEE[card]} rupees plus GST fits the {p.fee} fee preference")
    if p.spend and p.spend in SPEND_FIT[card]:
        out.append(f"suits a {p.spend.replace('_', ' ')} monthly spend")
    return out


def describe(step: dict) -> str:
    """Instruction for the LLM, from the engine's decision."""
    if step["action"] == "ask":
        return (f"NEXT QUESTION ({step['slot']}): ask this in your own words, in the current language, "
                f"one short question only: \"{step['question']}\"")
    if step["action"] == "stop":
        return "DO NOT RECOMMEND. " + step["reason"]
    alt = f" Alternative if they want to compare: {NAMES[step['alternative']]}." if step.get("alternative") else ""
    if step.get("trade_off"):
        t = step["trade_off"]
        alt = (f" TRADE-OFF: within their fee limit no card is built for their main need. Say this honestly: "
               f"{NAMES[t]} fits the need better but costs {FEE[t]} rupees a year plus GST (eligibility to be checked). "
               f"Let the customer choose between the two.")
    return (f"RECOMMEND: {NAMES[step['card']]}. Why it fits: {'; '.join(step['reasons'])}. "
            f"Must say: {step['must_say']} Eligibility checks are preliminary (Indian nationals; final approval and "
            f"limit are the bank's decision). {step['relaxed_note']}{alt} "
            "Pitch it in two or three short sentences using facts from the knowledge base, then ask if they would like to apply.")
