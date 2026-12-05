"""100 retrieval test cases for Vijay's knowledge base.

Each case: (id, prior_focus, vijay_said_last, customer_says, must, only, rules)
  prior_focus  cards already being discussed before this turn
  must         chunk ids that MUST be in what the LLM is given
  only         if set, every card-specific chunk given must be about one of these cards
  rules        if set, the recommendation-rules chunk must be one of these
"""

FR, MB, MIL = "FREEDOM", "MONEYBACK+", "MILLENNIA"
PG, PP, UPI = "PIXEL GO", "PIXEL PLAY", "HDFC UPI RUPAY"
DCP, RG, DBM, INF = "DINERS CLUB PRIVILEGE", "REGALIA GOLD", "DINERS CLUB BLACK METAL", "INFINIA METAL"
SEG = "SEGMENTS AND FILTERS"


def P(*cards):
    return ["PRODUCT:" + c for c in cards]


def R(*cards):
    return {"RULES:" + c for c in cards}


CASES = [
    # ---------- A. Named card, fact questions (no card discussed before) ----------
    ("A01", [], "", "What is the annual fee for Regalia Gold?", P(RG), [RG], None),
    ("A02", [], "", "Millennia ka annual fee kitna hai?", P(MIL), [MIL], None),
    ("A03", [], "", "What cashback does Millennia give on Amazon?", P(MIL), [MIL], None),
    ("A04", [], "", "Does the Freedom card have any joining fee?", P(FR), [FR], None),
    ("A05", [], "", "What rewards do I get on MoneyBack plus?", P(MB), [MB], None),
    ("A06", [], "", "Tell me about the PIXEL Go card", P(PG), [PG], None),
    ("A07", [], "", "How do PIXEL Play packs work?", P(PP), [PP], None),
    ("A08", [], "", "What is the forex markup on Regalia Gold?", P(RG), [RG], None),
    ("A09", [], "", "What's the interest rate on Diners Club Privilege?", P(DCP), [DCP], None),
    ("A10", [], "", "Is INFINIA available for me?", P(INF), [INF], R(INF)),
    ("A11", [], "", "What's the eligibility for Diners Black Metal?", P(DBM), [DBM], None),
    ("A12", [], "", "Can I use the UPI RuPay card on merchant QR codes?", P(UPI), [UPI], None),
    ("A13", [], "", "Lounge access on Regalia Gold, how many visits?", P(RG), [RG], None),
    ("A14", [], "", "What's the minimum income for Millennia?", P(MIL), [MIL], None),
    ("A15", [], "", "Is PIXEL Go lifetime free?", P(PG), [PG], None),
    ("A16", [], "", "How do I get the Diners Privilege fee waived?", P(DCP), [DCP], None),
    ("A17", [], "", "What is the fee for the Black Metal card?", P(DBM), [DBM], None),
    ("A18", [], "", "Are MoneyBack plus CashPoints the same as cashback?", P(MB), [MB], None),
    ("A19", [], "", "Freedom card income requirement for self employed?", P(FR), [FR], None),
    ("A20", [], "", "What's the late payment fee on Millennia?", P(MIL), [MIL], None),
    ("A21", [], "", "INFINIA forex markup?", P(INF), [INF], None),
    ("A22", [], "", "What are the Regalia Gold milestone benefits?", P(RG), [RG], None),
    ("A23", [], "", "Is Diners Club Privilege accepted everywhere?", P(DCP), [DCP], None),
    ("A24", [], "", "PIXEL Play annual fee and waiver?", P(PP), [PP], None),
    ("A25", [], "", "What's the fee on the UPI RuPay card?", P(UPI), [UPI], None),

    # ---------- B. Follow-ups that don't name the card ----------
    ("B01", [MIL], "Millennia gives five percent cashback on Amazon and Flipkart. The fee is one thousand rupees plus GST.",
     "Is there lounge access?", P(MIL), [MIL], R(MIL)),
    ("B02", [MIL], "Would you like to know anything else?", "What about the forex markup on that card?", P(MIL), [MIL], R(MIL)),
    ("B03", [RG], "Regalia Gold suits your travel well.", "How do I get the fee waived?", P(RG), [RG], R(RG)),
    ("B04", [MIL], "Anything else I can help with?", "What's the interest if I miss a payment?", P(MIL), [MIL], None),
    ("B05", [DCP], "Diners Club Privilege fits your dining and movies.", "Can I use it abroad?", P(DCP), [DCP], None),
    ("B06", [MB], "MoneyBack plus works well for groceries.", "Who is it best suited for?", P(MB), [MB], R(MB)),
    ("B07", [PG], "PIXEL Go has simple digital cashback.", "I already have an HDFC card, can I still get it?", P(PG), [PG], R(PG)),
    ("B08", [RG], "Regalia Gold has lounge access and travel points.", "What documents do I need to apply?",
     P(RG) + ["FAQ:G07"], [RG], None),
    ("B09", [MIL], "Millennia is a good fit.", "How do I redeem the cashback?", P(MIL), [MIL], None),
    ("B10", [UPI], "The UPI RuPay card lets you pay at merchant QR codes.", "Can I send money to my friend with it?",
     P(UPI) + ["FAQ:G21"], [UPI], None),
    ("B11", [DBM], "Black Metal is built for frequent international travel.", "Is golf included?", P(DBM), [DBM], None),
    ("B12", [FR], "Freedom is a simple first card.", "What's the eligibility?", P(FR), [FR], None),
    ("B13", [PP], "PIXEL Play lets you choose reward packs.", "Can I change my pack later?", P(PP), [PP], None),
    ("B14", [MIL], "It is waived if you spend one lakh in a year.", "And if I don't spend that much?", P(MIL), [MIL], R(MIL)),
    ("B15", [RG], "Regalia Gold is a strong travel card.", "How many lounge visits per year?", P(RG), [RG], None),
    ("B16", [MIL], "Millennia gives cashback on popular online brands.", "Does it give cashback on Swiggy?", P(MIL), [MIL], None),
    ("B17", [INF], "INFINIA Metal is invitation only.", "I don't have an invitation.", P(INF), [INF, DBM, RG], R(INF, DBM, RG)),
    ("B18", [DCP], "Diners Club Privilege suits you.", "What's the annual fee again?", P(DCP), [DCP], None),
    ("B19", [MB], "MoneyBack plus rewards your shopping.", "Can I convert purchases to EMI?", P(MB) + ["FAQ:G19"], [MB], None),
    ("B20", [PG], "PIXEL Go has a lifetime free campaign.", "Is that offer still valid?", P(PG), [PG], None),

    # ---------- C. Comparisons ----------
    ("C01", [MIL], "Millennia fits you. Would you like to compare it with MoneyBack plus?", "Yes, what's the difference?",
     P(MIL, MB), [MIL, MB], None),
    ("C02", [], "", "Millennia or MoneyBack plus, which is better for me?", P(MIL, MB), [MIL, MB], None),
    ("C03", [], "", "PIXEL Go vs PIXEL Play?", P(PG, PP), [PG, PP], None),
    ("C04", [], "", "Regalia Gold or Diners Privilege for travel?", P(RG, DCP), [RG, DCP], None),
    ("C05", [], "", "Black Metal versus INFINIA?", P(DBM, INF), [DBM, INF], None),
    ("C06", [RG], "Regalia Gold has a fee of two thousand five hundred rupees plus GST.", "Is there a cheaper travel card?",
     [], None, R(DCP, RG)),
    ("C07", [MIL], "Millennia is a good fit for online shopping.", "Compare it with PIXEL Play", P(MIL, PP), [MIL, PP], None),
    ("C08", [], "", "Freedom or MoneyBack plus?", P(FR, MB), [FR, MB], None),
    ("C09", [UPI], "The UPI RuPay card works on merchant QR codes.", "PIXEL RuPay or this UPI card, which one?",
     P(UPI), [UPI, PG, PP], None),
    ("C10", [DBM], "Black Metal suits frequent international travel.", "Is Regalia Gold enough instead?", P(RG, DBM), [RG, DBM], None),

    # ---------- D. Switching cards mid-call ----------
    ("D01", [MIL], "Millennia fits your shopping.", "Actually tell me about Regalia Gold.", P(RG), [RG, MIL], None),
    ("D02", [MIL, MB], "Both are good for shopping.", "What about Diners Privilege?", P(DCP), [DCP, MIL, MB], None),
    ("D03", [RG], "Regalia Gold is great for travel.", "Forget travel, I mainly want cashback on online shopping",
     [], None, R(MIL, PP)),
    ("D04", [PG], "PIXEL Go may not be available to existing HDFC cardholders.",
     "I already have an HDFC card, so what else can I get?", [], None, R(MIL, MB, FR, UPI)),
    ("D05", [MIL], "Millennia costs one thousand rupees plus GST.", "Is there any other card with a lower fee?",
     [], None, R(MB, FR, PG, UPI)),
    ("D06", [DCP], "Diners Club Privilege suits dining.", "What's the fee on INFINIA?", P(INF), [INF, DCP], None),
    ("D07", [FR], "Freedom costs five hundred rupees plus GST.", "And the MoneyBack plus fee?", P(MB), [MB, FR], None),
    ("D08", [MIL], "Millennia fits your shopping.", "Tell me about Black Metal", P(DBM), [DBM, MIL], None),

    # ---------- E. Discovery: which card fits these needs ----------
    ("E01", [], "Where do you spend the most?", "I mostly shop online on Amazon and Flipkart and want cashback", [], None, R(MIL)),
    ("E02", [], "Where do you spend the most?", "I travel abroad three or four times a year and want lounge access", [], None, R(RG, DBM)),
    ("E03", [], "Where do you spend the most?", "I eat out a lot and watch movies every weekend", [], None, R(DCP)),
    ("E04", [], "Is this your first card?", "Yes it's my first credit card, I spend very little, I want something simple",
     [], None, R(FR, PG)),
    ("E05", [], "How do you usually pay?", "I pay for everything with UPI by scanning QR codes", [], None, R(UPI)),
    ("E06", [], "Where do you spend the most?", "Groceries and household things, I want rewards with a low fee", [], None, R(MB)),
    ("E07", [], "What kind of rewards do you like?", "I want to choose my own reward categories", [], None, R(PP)),
    ("E08", [], "Where do you spend the most?", "I fly for work every month within India, flights and hotels", [], None, R(RG)),
    ("E09", [], "How do you like to manage your card?", "Fully on my phone, digital first, simple cashback", [], None, R(PG, PP)),
    ("E10", [], "Where do you spend the most?", "Luxury international travel, golf, concierge, I spend over three lakh a month",
     [], None, R(DBM, INF)),
    ("E11", [], "Where do you spend the most?", "Food delivery on Swiggy and Zomato is my biggest spend", [], None, R(MIL, PP)),
    ("E12", [], "Any fee preference?", "I only want a lifetime free card", [], None, R(PG, PP, SEG)),
    ("E13", [], "How much do you spend monthly?", "About twenty thousand a month on everyday stuff", [], None, R(FR, MB)),
    ("E14", [], "Cashback or reward points?", "Cashback please, I don't travel at all", [], None, R(MIL, MB, PG)),
    ("E15", [], "Any fee preference?", "I'm happy to pay a high fee for premium international benefits", [], None, R(DBM, RG, INF)),

    # ---------- F. General questions ----------
    ("F01", [], "", "Will my credit score be checked?", ["FAQ:G08"], None, None),
    ("F02", [], "", "What documents do I need?", ["FAQ:G07"], None, None),
    ("F03", [], "", "What if my card gets lost or stolen?", ["FAQ:G25"], None, None),
    ("F04", [], "", "Can you guarantee I'll get approved?", ["FAQ:G06"], None, None),
    ("F05", [], "", "Is first year free the same as lifetime free?", ["FAQ:G02"], None, None),
    ("F06", [], "", "Why don't you offer co-branded cards like the Swiggy HDFC card?", ["FAQ:G31"], None, None),
    ("F07", [], "", "How did you get my phone number?", ["FAQ:G29"], None, None),
    ("F08", [], "", "Can I withdraw cash from an ATM with a credit card?", ["FAQ:G17"], None, None),
    ("F09", [MIL], "Millennia is a good fit.", "Do reward points expire?", P(MIL) + ["FAQ:G12"], [MIL], None),
    ("F10", [RG], "Regalia Gold suits your travel.", "Can I get an add-on card for my wife?", P(RG) + ["FAQ:G24"], [RG], None),
    ("F11", [], "", "How much GST is charged on card fees?", ["FAQ:G04"], None, None),
    ("F12", [], "", "I have a lot of unpaid credit card debt, can I still get another card?", ["FAQ:G27"], None, None),

    # ---------- G. Hindi and Hinglish ----------
    ("G01", [], "", "मिलेनिया कार्ड की फीस कितनी है?", P(MIL), [MIL], None),
    ("G02", [MIL], "मिलेनिया कार्ड पर पाँच प्रतिशत कैशबैक मिलता है।", "इसमें लाउंज एक्सेस है क्या?", P(MIL), [MIL], None),
    ("G03", [], "", "रेगालिया गोल्ड के बारे में बताइए", P(RG), [RG], None),
    ("G04", [], "आप सबसे ज़्यादा कहाँ खर्च करते हैं?", "Mujhe online shopping pe cashback chahiye", [], None, R(MIL)),
    ("G05", [], "आप सबसे ज़्यादा कहाँ खर्च करते हैं?", "मैं बहुत ट्रैवल करता हूँ, एयरपोर्ट लाउंज चाहिए", [], None, R(RG, DBM, DCP)),
    ("G06", [RG], "Regalia Gold travel ke liye accha hai.", "iska forex markup kitna hai?", P(RG), [RG], None),
    ("G07", [], "", "पिक्सेल गो लाइफटाइम फ्री है क्या?", P(PG), [PG], None),
    ("G08", [MB], "MoneyBack plus shopping pe rewards deta hai.", "kya ye cashback deta hai ya points?", P(MB), [MB], None),
    ("G09", [], "", "Diners privilege ka fee kya hai", P(DCP), [DCP], None),
    ("G10", [], "आप कैसे पेमेंट करते हैं?", "मुझे यूपीआई से क्यूआर स्कैन करके पेमेंट करना है", [], None, R(UPI)),
]

assert len(CASES) == 100, len(CASES)
assert len({c[0] for c in CASES}) == 100
