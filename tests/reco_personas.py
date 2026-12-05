"""Hand-written customer personas with the answer a good human advisor would give.

Each persona: (id, story, hidden answers, expected card(s), questions that MUST be asked first).
The engine asks; the simulated customer answers from the hidden answers (anything not listed
is answered with a neutral default). Run: uv run scripts/persona_test.py
"""
FR, MB, MIL = "FREEDOM", "MONEYBACK+", "MILLENNIA"
PG, PP, UPI = "PIXEL GO", "PIXEL PLAY", "HDFC UPI RUPAY"
DCP, RG, DBM, INF = "DINERS CLUB PRIVILEGE", "REGALIA GOLD", "DINERS CLUB BLACK METAL", "INFINIA METAL"
STOP = "stop"

NEUTRAL = dict(reward="simple", fee="low", travel_scope="domestic", travel_freq="occasional",
               income="50k_1l", age="21_40", employment="salaried", govt_employee=False, upi_must=False, has_hdfc=False, prior_pixel=False,
               digital_first=False, premium_ok=False, infinia_invite=False)

PERSONAS = [
    # ---- everyday: UPI question decides between PIXEL Go / Freedom / UPI RuPay ----
    ("P01", "First job, 15k/month on daily stuff, scans UPI everywhere, no HDFC card",
     dict(need="everyday", spend="low", upi_must=True, has_hdfc=False, prior_pixel=False, fee="ltf"), {PG}, ["upi_must", "has_hdfc", "prior_pixel"]),
    ("P02", "Same as P01 but already has an HDFC Freedom card",
     dict(need="everyday", spend="low", upi_must=True, has_hdfc=True, fee="low"), {UPI}, ["upi_must", "has_hdfc"]),
    ("P03", "Everyday spender, does not care about UPI, wants something simple and cheap",
     dict(need="everyday", spend="very_low", upi_must=False, reward="simple", fee="low"), {FR, PG}, ["upi_must"]),
    ("P04", "Everyday spender who held PIXEL Go before, UPI a must",
     dict(need="everyday", spend="low", upi_must=True, has_hdfc=False, prior_pixel=True, fee="low"), {FR, MB}, ["has_hdfc", "prior_pixel"]),
    ("P05", "Everyday spender, wants reward points, 30k/month",
     dict(need="everyday", spend="moderate", upi_must=False, reward="points", fee="low"), {MB}, ["upi_must", "reward"]),
    # ---- groceries ----
    ("P06", "Family groceries and household bills, 30k/month, happy with points",
     dict(need="groceries", spend="moderate", upi_must=False, reward="points", fee="low"), {MB}, ["upi_must", "reward"]),
    ("P07", "Groceries, wants to pick own categories, app-savvy, new to HDFC",
     dict(need="groceries", spend="moderate", upi_must=False, reward="personalised", fee="low", digital_first=True), {PP}, ["reward", "has_hdfc"]),
    ("P08", "Groceries, wants personalised packs, but is an existing HDFC cardholder",
     dict(need="groceries", spend="moderate", upi_must=False, reward="personalised", fee="low", has_hdfc=True), {MB}, ["has_hdfc"]),
    # ---- online shopping ----
    ("P09", "Amazon/Myntra/Swiggy 40k/month, wants cashback, fine with 1,000 fee",
     dict(need="online_shopping", spend="moderate", upi_must=False, reward="cashback", fee="low", income="50k_1l"), {MIL}, ["reward", "income"]),
    ("P10", "Online shopper earning 25k/month (below Millennia's published income)",
     dict(need="online_shopping", spend="low", upi_must=False, reward="cashback", fee="low", income="25k_35k"), {PP, MB}, ["income"]),
    ("P11", "Online shopper who wants lifetime free, new to HDFC",
     dict(need="online_shopping", spend="low", upi_must=False, reward="cashback", fee="ltf"), {PP, PG}, ["has_hdfc", "prior_pixel"]),
    ("P12", "Online shopper, UPI is a must, new to HDFC",
     dict(need="online_shopping", spend="moderate", upi_must=True, reward="cashback", fee="low"), {PP}, ["upi_must", "has_hdfc"]),
    ("P13", "Online shopper wants lifetime free but already holds an HDFC card",
     dict(need="online_shopping", spend="low", upi_must=False, reward="cashback", fee="ltf", has_hdfc=True), {MIL, MB}, ["has_hdfc"]),
    # ---- dining ----
    ("P14", "Weekend dinners and movies, 40k/month, earns 80k",
     dict(need="dining", spend="moderate", upi_must=False, fee="low", income="50k_1l"), {DCP}, ["income"]),
    ("P15", "Dining lover but only wants lifetime free, new to HDFC",
     dict(need="dining", spend="low", upi_must=False, fee="ltf"), {PP}, ["has_hdfc", "prior_pixel"]),
    ("P16", "Dining, earns 25k (below Privilege income)",
     dict(need="dining", spend="low", upi_must=False, fee="low", income="25k_35k"), {PP, MIL, MB}, []),
    # ---- travel: domestic vs international, frequency, forex ----
    ("P17", "Domestic trips every few months, 60k/month spend, fine with 2,500 fee, earns 1.5L",
     dict(need="travel", spend="high", travel_scope="domestic", travel_freq="regular", fee="mid", income="1_5l_2_5l"), {RG}, ["travel_scope", "travel_freq", "income"]),
    ("P18", "Flies abroad every month, spends 2L, fine with premium fee, earns 4L",
     dict(need="travel", spend="very_high", travel_scope="international", travel_freq="frequent", fee="premium",
          premium_ok=True, income="above_2_5l"), {DBM}, ["travel_scope", "travel_freq", "premium_ok", "income"]),
    ("P19", "Same as P18 but does not want to pay 10,000",
     dict(need="travel", spend="very_high", travel_scope="international", travel_freq="frequent", fee="premium",
          premium_ok=False, income="above_2_5l"), {RG}, ["premium_ok"]),
    ("P20", "One holiday a year in India, 30k/month, low fee",
     dict(need="travel", spend="moderate", travel_scope="domestic", travel_freq="occasional", fee="low", income="50k_1l"), {DCP}, ["travel_scope", "travel_freq"]),
    ("P21", "International twice a year, 70k/month, mid fee, earns 1.6L (2% forex matters)",
     dict(need="travel", spend="high", travel_scope="international", travel_freq="occasional", fee="mid", income="1_5l_2_5l"), {RG}, ["travel_scope", "income"]),
    ("P22", "Frequent domestic flyer but earns only 60k (below Regalia Gold income)",
     dict(need="travel", spend="moderate", travel_scope="domestic", travel_freq="frequent", fee="mid", income="50k_1l"), {DCP}, ["income"]),
    ("P23", "Travels a lot but wants a lifetime-free card",
     dict(need="travel", spend="moderate", travel_scope="domestic", travel_freq="regular", fee="ltf"), {PP, PG}, ["travel_scope"]),
    # ---- UPI-first ----
    ("P24", "Pays every chai and auto by UPI QR, already has HDFC Millennia",
     dict(need="upi", spend="low", has_hdfc=True, fee="low"), {UPI}, ["has_hdfc"]),
    ("P25", "UPI-first, no HDFC card yet",
     dict(need="upi", spend="low", has_hdfc=False, prior_pixel=False, fee="low"), {PG, PP}, ["has_hdfc", "prior_pixel"]),
    ("P26", "UPI-first, no HDFC card, held PIXEL before",
     dict(need="upi", spend="low", has_hdfc=False, prior_pixel=True, fee="low"), {FR, MB}, ["has_hdfc", "prior_pixel"]),
    # ---- premium ----
    ("P27", "Has an INFINIA invitation from the bank",
     dict(need="premium", spend="very_high", travel_scope="international", infinia_invite=True, fee="premium", income="above_2_5l"), {INF}, ["infinia_invite"]),
    ("P28", "Wealthy, golf and lounges, international, premium fee fine, no invitation",
     dict(need="premium", spend="very_high", travel_scope="international", travel_freq="frequent", fee="premium",
          premium_ok=True, income="above_2_5l"), {DBM}, ["infinia_invite", "premium_ok", "income"]),
    ("P29", "Wants premium perks but only earns 80k",
     dict(need="premium", spend="high", travel_scope="international", fee="premium", premium_ok=True, income="50k_1l"), {DCP}, ["income"]),
    # ---- high spend alone must NOT give a premium card ----
    ("P30", "Spends 1.5L a month on groceries and bills, earns 5L",
     dict(need="groceries", spend="very_high", fee="premium", income="above_2_5l", reward="points"), {MB, PP, MIL}, ["upi_must"]),
    ("P31", "Spends 1.2L online, earns 3L",
     dict(need="online_shopping", spend="very_high", fee="premium", income="above_2_5l", reward="cashback"), {MIL}, ["reward"]),
    # ---- debt stress ----
    ("P32", "Struggling to pay existing card dues", dict(need="everyday", spend="low", debt_stress=True), {STOP}, []),
    # ---- fee caps ----
    ("P33", "Online shopper, will not pay more than ~1,000, wants cashback, earns 50k",
     dict(need="online_shopping", spend="high", fee="low", reward="cashback", income="50k_1l"), {MIL}, ["income"]),
    ("P34", "Travel need but strict low fee, earns 2L",
     dict(need="travel", spend="high", travel_scope="international", travel_freq="regular", fee="low", income="1_5l_2_5l"), {DCP}, ["travel_scope"]),
    # ---- PIXEL restriction for existing HDFC customers ----
    ("P35", "Existing HDFC customer wants app-only card with simple cashback",
     dict(need="everyday", spend="low", reward="cashback", fee="low", has_hdfc=True, digital_first=True), {FR, MB}, ["has_hdfc"]),
    ("P36", "Student, tiny spends, first card, lifetime free",
     dict(need="everyday", spend="very_low", fee="ltf", has_hdfc=False, prior_pixel=False), {PG}, ["has_hdfc", "prior_pixel"]),
    ("P37", "Student, tiny spends, lifetime free, but already had PIXEL",
     dict(need="everyday", spend="very_low", fee="ltf", has_hdfc=False, prior_pixel=True), {FR}, ["prior_pixel"]),
    # ---- mixed ----
    ("P38", "Swiggy/Zomato heavy, cashback, UPI not needed, earns 60k",
     dict(need="online_shopping", spend="moderate", reward="cashback", fee="low", income="50k_1l"), {MIL}, ["upi_must", "reward"]),
    ("P39", "Movies and restaurants, UPI a must, new to HDFC",
     dict(need="dining", spend="moderate", upi_must=True, fee="low", income="50k_1l"), {PP}, ["upi_must", "has_hdfc"]),
    ("P40", "Business traveller abroad monthly, premium fee ok but earns 1.5L only",
     dict(need="travel", spend="very_high", travel_scope="international", travel_freq="frequent", fee="premium",
          premium_ok=True, income="1_5l_2_5l"), {RG}, ["income"]),
    # ---- age, employment and income criteria from the product fact sheets ----
    ("P41", "45-year-old online shopper wants cashback (Millennia is only for ages 21-40)",
     dict(need="online_shopping", spend="moderate", reward="cashback", fee="low", age="41_60", has_hdfc=False, prior_pixel=False),
     {PP, MB}, ["age"]),
    ("P42", "19-year-old student wants a first card", dict(need="everyday", spend="very_low", fee="ltf", age="under_21"), {STOP}, ["age"]),
    ("P43", "Self-employed shop owner, ITR 4 lakh a year (below the 6 lakh minimum), groceries",
     dict(need="groceries", spend="moderate", fee="low", employment="self_employed", income="25k_35k"), {STOP}, ["employment", "income"]),
    ("P44", "Self-employed consultant, ITR 20 lakh, travels domestic every few months, mid fee",
     dict(need="travel", spend="high", travel_scope="domestic", travel_freq="regular", fee="mid",
          employment="self_employed", income="1_5l_2_5l"), {RG}, ["employment", "income"]),
    ("P45", "Government officer earning 1.2 lakh, travels every few months, mid fee (Regalia Gold > 1 lakh for govt)",
     dict(need="travel", spend="high", travel_scope="domestic", travel_freq="regular", fee="mid", income="1l_1_5l",
          govt_employee=True), {RG}, ["govt_employee"]),
    ("P46", "Private-sector employee earning 1.2 lakh, same travel (Regalia Gold needs > 1.5 lakh)",
     dict(need="travel", spend="high", travel_scope="domestic", travel_freq="regular", fee="mid", income="1l_1_5l",
          govt_employee=False), {DCP}, ["govt_employee"]),
    ("P47", "Salaried 63-year-old (salaried limit is 60)", dict(need="dining", spend="moderate", fee="low", age="61_65"), {STOP}, ["age"]),
    ("P48", "Self-employed 63-year-old doctor, ITR 12 lakh, dining (self-employed limit is 65)",
     dict(need="dining", spend="moderate", fee="low", age="61_65", employment="self_employed", income="1l_1_5l"), {DCP}, ["age", "employment"]),
    ("P49", "Salaried 18k/month, wants MoneyBack+ style rewards on groceries (MoneyBack+ needs > 20k)",
     dict(need="groceries", spend="low", reward="points", fee="low", income="12k_20k", has_hdfc=True), {FR}, ["income"]),
    ("P50", "Online shopper earning 30k, existing HDFC customer (Millennia needs 35k, PIXEL blocked)",
     dict(need="online_shopping", spend="low", reward="cashback", fee="low", income="25k_35k", has_hdfc=True), {MB}, ["income"]),
]
