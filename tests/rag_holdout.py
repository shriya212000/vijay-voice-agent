"""40 held-out cases, written AFTER the retriever was built, never used for tuning.
Same format as rag_cases.py. Run: uv run scripts/rag_test.py --holdout
"""
from tests.rag_cases import DBM, DCP, FR, INF, MB, MIL, PG, PP, RG, SEG, UPI, P, R

CASES = [
    # named, different wording / speech-to-text spellings
    ("H01", [], "", "how much do I pay every year for the regalia card", P(RG), [RG], None),
    ("H02", [], "", "millenium card cashback on myntra?", P(MIL), [MIL], None),
    ("H03", [], "", "tell me the joining charges of money back plus", P(MB), [MB], None),
    ("H04", [], "", "infinity metal card benefits please", P(INF), [INF], None),
    ("H05", [], "", "is the diners black card good for golf", P(DBM), [DBM], None),
    ("H06", [], "", "what is the salary needed for regalia gold", P(RG), [RG], None),
    ("H07", [], "", "pixel play rupay variant works on upi?", P(PP), [PP], None),
    ("H08", [], "", "freedom card fuel surcharge?", P(FR), [FR], None),
    # follow-ups
    ("H09", [MB], "MoneyBack plus gives CashPoints on Amazon and BigBasket.", "how do I use those points", P(MB), [MB], None),
    ("H10", [DBM], "Diners Black Metal has premium lounges.", "and the yearly charges?", P(DBM), [DBM], None),
    ("H11", [PP], "PIXEL Play lets you pick merchant packs.", "can my existing hdfc card holders get this", P(PP), [PP], None),
    ("H12", [RG], "Regalia Gold has milestone vouchers.", "what's the interest if I roll over my bill", P(RG), [RG], None),
    ("H13", [MIL], "Millennia gives one percent on other spends.", "what if I pay late", P(MIL), [MIL], None),
    ("H14", [UPI], "It needs a primary HDFC credit card.", "what's its annual fee", P(UPI), [UPI], None),
    ("H15", [FR], "Freedom earns CashPoints.", "do these points expire?", P(FR) + ["FAQ:G12"], [FR], None),
    ("H16", [DCP], "Privilege has dining benefits.", "does it have airport lounge", P(DCP), [DCP], None),
    ("H17", [INF], "INFINIA is invitation only.", "what's the forex fee on it", P(INF), [INF], None),
    ("H18", [PG], "PIXEL Go is managed in the PayZapp app.", "can I get an add on card", P(PG) + ["FAQ:G24"], [PG], None),
    # comparisons / switches
    ("H19", [], "", "which is better, regalia or black metal?", P(RG, DBM), [RG, DBM], None),
    ("H20", [MB], "MoneyBack plus suits groceries.", "how is millennia different", P(MIL, MB), [MIL, MB], None),
    ("H21", [MIL], "Millennia fits online shopping.", "something with no annual fee instead?", [], None, R(PG, PP, FR, MB)),
    ("H22", [RG], "Regalia Gold suits travel.", "ok what about infinia", P(INF), [INF, RG], None),
    ("H23", [DCP], "Privilege fits dining.", "I'd rather have a travel card", [], None, R(RG, DBM)),
    # discovery
    ("H24", [], "Where do you spend most?", "mostly zomato orders and myntra shopping", [], None, R(MIL, PP)),
    ("H25", [], "Where do you spend most?", "business trips every week, I live in airports", [], None, R(RG, DBM)),
    ("H26", [], "Where do you spend most?", "weekend dinners and movie tickets", [], None, R(DCP)),
    ("H27", [], "How do you pay?", "I scan QR at every shop", [], None, R(UPI)),
    ("H28", [], "Is this your first card?", "yes first card, student, very small spends", [], None, R(FR, PG)),
    ("H29", [], "Where do you spend?", "monthly kirana and household bills", [], None, R(MB, FR)),
    ("H30", [], "Any preference?", "I don't want to pay any fees ever", [], None, R(PG, PP, SEG)),
    ("H31", [], "Where do you spend?", "I don't travel, I just shop online", [], None, R(MIL, PP, MB)),
    ("H32", [], "Any preference?", "I got an invitation for infinia from my relationship manager", P(INF), None, R(INF)),
    # general
    ("H33", [], "", "will this affect my cibil score", ["FAQ:G08"], None, None),
    ("H34", [], "", "can I pay my rent with the card", ["FAQ:G20"], None, None),
    ("H35", [], "", "can I convert a big purchase into EMIs", ["FAQ:G19"], None, None),
    # Hindi / Hinglish
    ("H36", [], "", "रेगलिया कार्ड में लाउंज मिलता है?", P(RG), [RG], None),
    ("H37", [MIL], "मिलेनिया की फीस एक हज़ार रुपये है।", "ये फीस माफ़ कैसे होगी?", P(MIL), [MIL], None),
    ("H38", [], "आप कहाँ खर्च करते हैं?", "मुझे रेस्टोरेंट और मूवी के लिए कार्ड चाहिए", [], None, R(DCP)),
    ("H39", [], "Aap kahan kharch karte hain?", "zyada tar online shopping aur food delivery", [], None, R(MIL, PP)),
    ("H40", [RG], "Regalia Gold travel ke liye accha hai.", "iski eligibility kya hai?", P(RG), [RG], None),
]

assert len(CASES) == 40
