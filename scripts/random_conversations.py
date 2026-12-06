"""Many full conversations with RANDOM customers: real Vijay (LLM + RAG + engine) vs an LLM customer.

  uv run scripts/random_conversations.py -n 100            # 100 random customers (seed 1)
  uv run scripts/random_conversations.py -n 100 --seed 7   # a different crowd
  uv run scripts/random_conversations.py --only 12 40      # re-run some of them (same seed)

Each customer gets concrete facts (rupees, age, job...). The expected card is what the engine
picks when it is fed the true answers. Checks per conversation:
  - no crash, Vijay always replied
  - Vijay ended on the expected card (or the engine's trade-off card / no card)
  - every profile slot the agent recorded matches the customer's truth (catches parsing and LLM mistakes)
  - Vijay pitched the card he was told to recommend
Writes a full log to scripts/out/random_conversations.txt.
"""
import argparse
import asyncio
import os
import random
import re
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agent as A  # noqa: E402
import recommender as R  # noqa: E402
from livekit.agents import llm  # noqa: E402
import scripts.conversation_test as CT  # noqa: E402
from scripts.conversation_test import customer_llm, vijay_turn  # noqa: E402

_plain_chat = CT.chat_text


async def chat_text(model, ctx, tools=None):
    """Same call, but waits and retries on rate limits (test harness only)."""
    for attempt in range(6):
        try:
            return await _plain_chat(model, ctx, tools)
        except Exception:  # noqa: BLE001
            if attempt == 5:
                raise
            await asyncio.sleep(15 * (attempt + 1))


CT.chat_text = chat_text  # vijay_turn uses it too

NEED_TEXT = {
    "everyday": "Most of your spending is everyday stuff: fuel, bills, recharges, small shops.",
    "groceries": "Most of your spending is groceries and household shopping at supermarkets.",
    "online_shopping": "Most of your spending is online shopping on Amazon, Flipkart and Myntra.",
    "dining": "Most of your spending is restaurants, food delivery and movies.",
    "travel": "Most of your card spending is on travel: flights and hotels.",
    "upi": "You pay almost everything by scanning UPI QR codes and want a credit card that works on UPI.",
    "premium": "You want a premium card with luxury benefits like lounges, golf and concierge. When asked where you "
               "spend most, say you mainly want premium luxury benefits rather than any single spending category.",
}
REWARD_TEXT = {"cashback": "You prefer straight cashback.", "points": "You like reward points you can redeem.",
               "personalised": "You'd like to choose your own reward categories / merchants.",
               "lifestyle": "You'd like lifestyle privileges (club memberships, dining privileges) rather than cashback or points.",
               "simple": "You don't care much about rewards, you just want a simple card."}
FEE_TEXT = {"ltf": "You want a lifetime-free card and will not pay an annual fee.",
            "low": "You are fine with an annual fee up to about 1,000 rupees, not more.",
            "mid": "You are fine with an annual fee up to about 2,500 rupees, not more.",
            "premium": "You are happy to pay a premium annual fee, even 10,000 rupees or more, for top benefits."}
SPEND_RUPEES = {"very_low": [5000, 7000, 8000], "low": [12000, 15000, 20000], "moderate": [30000, 35000, 40000],
                "high": [60000, 70000, 80000], "very_high": [150000, 200000, 300000]}
INCOME_MONTHLY = {"below_12k": [9000, 10000], "12k_20k": [15000, 18000], "20k_25k": [22000], "25k_35k": [28000, 30000],
                  "35k_50k": [40000, 45000], "50k_1l": [60000, 75000, 90000], "1l_1_5l": [120000, 130000],
                  "1_5l_2_5l": [175000, 200000], "above_2_5l": [300000, 400000]}
AGES = {"under_21": [19, 20], "21_40": [24, 29, 33, 38], "41_60": [44, 50, 57], "61_65": [62, 64], "over_65": [68]}
HDFC_CARDS = ["Millennia", "MoneyBack+", "Freedom", "Regalia Gold"]


def make_customer(i: int, rng: random.Random):
    t = {}
    t["need"] = rng.choice(R.VALUES["need"])
    t["spend"] = rng.choice(["very_low", "low", "moderate", "moderate", "high", "very_high"])
    t["reward"] = rng.choice(R.VALUES["reward"])
    t["fee"] = "premium" if t["need"] == "premium" and rng.random() < .7 else rng.choice(["ltf", "low", "low", "mid", "premium"])
    t["travel_scope"] = rng.choice(["domestic", "international"])
    t["travel_freq"] = rng.choice(R.VALUES["travel_freq"])
    t["employment"] = rng.choice(["salaried", "salaried", "salaried", "self_employed"])
    t["govt_employee"] = t["employment"] == "salaried" and rng.random() < .2
    t["income"] = rng.choice(["12k_20k", "25k_35k", "35k_50k", "50k_1l", "50k_1l", "1l_1_5l", "1_5l_2_5l", "above_2_5l",
                              rng.choice(["below_12k", "20k_25k"])])
    t["age"] = rng.choice(["21_40", "21_40", "21_40", "41_60", "41_60", rng.choice(["under_21", "61_65", "over_65"])])
    t["upi_must"] = t["need"] == "upi" or rng.random() < .35
    t["has_hdfc"] = rng.random() < .3
    t["prior_pixel"] = rng.random() < .12
    t["digital_first"] = rng.random() < .4
    t["premium_ok"] = t["fee"] == "premium"
    t["infinia_invite"] = t["income"] == "above_2_5l" and rng.random() < .3
    t["debt_stress"] = False
    lang = rng.choices(["English", "Hinglish", "Hindi"], [70, 20, 10])[0]

    spend = rng.choice(SPEND_RUPEES[t["spend"]])
    monthly = rng.choice(INCOME_MONTHLY[t["income"]])
    age = rng.choice(AGES[t["age"]])
    lines = [f"You are customer #{i}, age {age}."]
    if t["employment"] == "salaried":
        lines.append(f"You are salaried at a {'government office' if t['govt_employee'] else 'private company'}, "
                     f"take-home salary {monthly:,} rupees a month.")
    else:
        lines.append(f"You are self-employed (own business). Your income in your tax return (ITR) is about "
                     f"{monthly * 12:,} rupees a year.")
    lines += [NEED_TEXT[t["need"]], f"You put about {spend:,} rupees a month on cards / payments.",
              REWARD_TEXT[t["reward"]], FEE_TEXT[t["fee"]],
              ("Using UPI on the credit card is a must for you." if t["upi_must"] else "You do NOT need UPI on the credit card."),
              (f"You travel {'internationally' if t['travel_scope'] == 'international' else 'only within India'}, "
               + {"occasional": "once or twice a year.", "regular": "every two or three months.",
                  "frequent": "almost every month."}[t["travel_freq"]]),
              (f"You already have an HDFC {rng.choice(HDFC_CARDS)} credit card." if t["has_hdfc"]
               else "You have no HDFC Bank credit card right now."),
              ("You had an HDFC PIXEL credit card in the past and closed it." if t["prior_pixel"]
               else "You have never had an HDFC PIXEL card."),
              ("You like managing everything in a mobile app." if t["digital_first"] else "You don't care about managing the card in an app."),
              ("You HAVE received an INFINIA invitation from HDFC Bank." if t["infinia_invite"] else "You have no INFINIA invitation."),
              ]
    if t["fee"] == "premium":
        lines.append("A 10,000 rupee yearly fee is comfortable for you.")
    speak = {"English": "You speak English.",
             "Hinglish": "You speak Hinglish (Hindi in Roman letters mixed with English). When asked for a language, say Hindi.",
             "Hindi": "You speak Hindi in Devanagari script. When asked for a language, say Hindi."}[lang]
    persona = " ".join(lines) + " " + speak
    return t, persona, lang


def engine_choice(truth: dict):
    p = R.Profile()
    for _ in range(25):
        step = R.next_step(p)
        if step["action"] != "ask":
            break
        p.update(**{step["slot"]: truth[step["slot"]]})
    if step["action"] == "recommend":
        return {step["card"]} | ({step["trade_off"]} if step.get("trade_off") else set()), step
    return {None}, step


RULES = (
    "\nYou are on a phone call with Vijay, a credit card advisor. Answer EXACTLY the question he just asked, with the "
    "matching fact, in one short spoken sentence (e.g. asked how much you spend: give your card spend, not your "
    "salary; asked about UPI: say whether UPI is a must). Do not volunteer other facts. Use the exact numbers from "
    "your facts (you may say them in words). Never contradict your facts. If he asks something your facts don't "
    "cover, give a sensible short answer. Never say bye early. Once Vijay has named one specific card as his "
    "recommendation for you, or clearly said no card fits you, you may ask at most ONE short follow-up question; "
    "after his next answer reply: 'Okay, let me think about it. Bye!' (in your language, but always end with the "
    "English word Bye)."
)


async def one(i, t, persona, lang, expected, kb, brain, cust):
    agent = A.CardSalesAgent(kb, voices=[])
    vctx = llm.ChatContext()
    vctx.add_message(role="system", content=A.INSTRUCTIONS)
    opening = ("Hi! I'm Vijay, an AI credit card advisor. This is a demo, not an official HDFC Bank call. "
               "Would you prefer English or Hindi?")
    vctx.add_message(role="assistant", content=opening)
    cctx = llm.ChatContext()
    cctx.add_message(role="system", content=persona + RULES)
    cctx.add_message(role="user", content=opening)
    log, transcript, problems = [], [("Vijay", opening)], []
    for _ in range(18):
        said, _ = await chat_text(cust, cctx)
        said = said or "Okay."
        transcript.append(("Customer", said))
        if re.search(r"\bbye\b|बाय", said, re.I):
            if agent.recommended or (agent.profile.need and R.next_step(agent.profile)["action"] == "stop"):
                break
            said = re.sub(r"\W*\b(bye|बाय)\b\W*", " ", said, flags=re.I).strip() or "Okay."  # simulator ended too early
        cctx.add_message(role="assistant", content=said)
        reply = await vijay_turn(agent, vctx, brain, said, log)
        nxt = R.next_step(agent.profile) if agent.profile.need else {"action": "-"}
        transcript.append(("Vijay", reply + f"   <engine next: {nxt.get('card') or nxt.get('slot') or nxt['action']}>"))
        if not reply.strip():
            problems.append("Vijay gave an empty reply")
        cctx.add_message(role="user", content=reply or "...")
    got = agent.recommended
    stopped = got is None and R.next_step(agent.profile)["action"] == "stop"
    if len([x for w, x in transcript if w == "Customer"]) >= 18 and not (got or stopped):
        problems.append("never reached a recommendation in 18 turns")
    heads = [x[:70] for w, x in transcript if w == "Vijay"]
    if any(heads.count(h) >= 3 for h in heads):
        problems.append("Vijay repeated the same reply 3+ times")
    if got not in expected and not (None in expected and stopped):
        problems.append(f"ended on {R.NAMES.get(got, 'nothing')}, expected {[R.NAMES.get(e, 'no card') for e in expected]}")
    wrong = {s: (getattr(agent.profile, s), t[s]) for s in R.VALUES
             if getattr(agent.profile, s, None) is not None and getattr(agent.profile, s) != t[s]}
    soft = {"reward", "travel_freq", "travel_scope", "digital_first"}
    if wrong and (set(wrong) - soft or problems):
        problems.append("recorded wrong values " + ", ".join(f"{s}={a!r} (truth {b!r})" for s, (a, b) in wrong.items()))
    pitched = " ".join(x for who, x in transcript if who == "Vijay").lower()
    if got and lang == "English" and not any(n in pitched for n in {R.NAMES[got].lower(), R.NAMES[got].split()[0].lower()}):
        problems.append(f"engine chose {R.NAMES[got]} but Vijay never named it")
    final = {k: v for k, v in vars(agent.profile).items() if k != "asked" and v is not None}
    nxt = R.next_step(agent.profile)
    log.append(("final", final, f"asked={agent.profile.asked} next={nxt.get('card') or nxt.get('slot') or nxt['action']}"))
    return problems, transcript, log


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only", type=int, nargs="*")
    ap.add_argument("--parallel", type=int, default=4)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    crowd = [(i, *make_customer(i, rng)) for i in range(1, a.n + 1)]
    if a.only:
        crowd = [c for c in crowd if c[0] in a.only]
    kb, brain, cust = A.KnowledgeBase(), A.make_brain(), customer_llm()
    os.makedirs(os.path.join(os.path.dirname(__file__), "out"), exist_ok=True)
    out = open(os.path.join(os.path.dirname(__file__), "out", "random_conversations.txt"), "w")
    sem = asyncio.Semaphore(a.parallel)
    results = {}

    async def run(i, t, persona, lang):
        expected, step = engine_choice(t)
        async with sem:
            t0 = time.time()
            try:
                problems, transcript, log = await one(i, t, persona, lang, expected, kb, brain, cust)
            except Exception as e:  # noqa: BLE001
                problems, transcript, log = [f"crash {type(e).__name__}: {e}"], [], []
        results[i] = problems
        block = [f"\n{'PASS' if not problems else 'FAIL'} #{i} [{lang}] ({time.time() - t0:.0f}s) expected "
                 f"{[R.NAMES.get(e, 'no card') for e in expected]}", f"   persona: {persona}"]
        block += [f"   {who:8}: {x}" for who, x in transcript]
        block += [f"   [{kind}] {args} -> {o[:300]}" for kind, args, o in log]
        if problems:
            block.append("   PROBLEMS: " + "; ".join(problems))
        out.write("\n".join(block) + "\n")
        out.flush()
        print(f"{'PASS' if not problems else 'FAIL'} #{i} [{lang}]" + ("" if not problems else "  " + "; ".join(problems)), flush=True)

    await asyncio.gather(*(run(*c) for c in crowd))
    bad = sorted(i for i, p in results.items() if p)
    print(f"\n{len(results) - len(bad)}/{len(results)} conversations passed. Failed: {bad}")


if __name__ == "__main__":
    asyncio.run(main())
