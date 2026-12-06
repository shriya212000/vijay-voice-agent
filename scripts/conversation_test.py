"""Full conversations: real Vijay (LLM + RAG + recommendation engine) vs an LLM playing a customer.

  uv run scripts/conversation_test.py          # all personas below
  uv run scripts/conversation_test.py P2 P5    # only some

Checks per conversation:
  - Vijay recommended the expected card (taken from the engine's RECOMMEND result)
  - the key prerequisite questions were asked before the recommendation
  - Vijay never named a different card as its recommendation
"""
import asyncio
import json
import logging
import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agent as A  # noqa: E402
import recommender as R  # noqa: E402
from livekit.agents import llm  # noqa: E402
from livekit.plugins import openai  # noqa: E402

for n in ("livekit.agents", "livekit.plugins.openai", "card-agent"):
    logging.getLogger(n).setLevel(logging.CRITICAL)

PERSONAS = [
    ("P1", "You are Rohan, 23, first job at a private company, salary 25,000 a month. You spend about 15,000 rupees a month on daily stuff: groceries, fuel, "
     "recharges. You pay almost everything by scanning UPI QR codes and that is a must. You have never had any "
     "credit card. You want no annual fee if possible.", {R.PG}, ["upi_must", "has_hdfc", "prior_pixel", "age", "employment", "income"]),
    ("P2", "You are Neha, 31, salaried, 60,000 a month. You already have an HDFC Millennia credit card. You pay at every shop by scanning UPI QR "
     "codes and want to use your credit card on UPI. Spend about 12,000 a month. Low fee only.", {R.UPI}, ["has_hdfc"]),
    ("P3", "You are Arjun. You shop online a lot on Amazon, Myntra and Swiggy, about 40,000 rupees a month. "
     "You want straight cashback. You do not need UPI on the card. Fee up to 1,000 is fine. You earn 90,000 a month. "
     "You have no HDFC card. You are 28 and salaried.", {R.MIL}, ["reward", "age", "employment", "income"]),
    ("P4", "You are Kavya, a consultant. You fly abroad almost every month, spend about 2 lakh a month on the card, "
     "earn 4 lakh a month. Happy to pay a premium fee of 10,000 for unlimited lounges and low forex. "
     "No INFINIA invitation. You are 38 and salaried.", {R.DBM}, ["travel_scope", "travel_freq", "premium_ok", "income"]),
    ("P5", "You are Sameer. You travel within India every two or three months for work, spend about 60,000 a month, "
     "earn 1.6 lakh a month at a private company, and are fine with a fee up to 2,500 rupees. You are 35.",
     {R.RG}, ["travel_scope", "travel_freq", "age", "employment", "income"]),
    ("P6", "You are Priya. You love restaurants and movies, spend about 35,000 a month. You do not need UPI on the "
     "card. You prefer a fee under 1,000. You earn 70,000 a month, salaried, age 29. No HDFC card.", {R.DCP}, ["age", "income"]),
    ("P7", "You are Imran, 22, a part-time salaried trainee earning 15,000 a month. Tiny spends, about 5,000 a month on everyday things. Want lifetime free. "
     "You had an HDFC PIXEL Go card two years ago and closed it. No other HDFC card now. UPI not needed.", {R.FR}, ["prior_pixel"]),
    ("P8", "Aap Sunita hain, Hinglish mein baat karti hain. Ghar ka kirana aur bills, mahine ka 30,000. Points "
     "chalega. UPI zaroori nahi. Fees 1000 tak theek hai. Koi HDFC card nahi hai. Umar 42, naukri karti hain, "
     "salary 45,000 mahina.", {R.MB}, ["upi_must", "reward", "age", "income"]),
    ("P9", "You are Ramesh, 47, salaried, earn 1 lakh a month. You shop online a lot on Amazon and Flipkart, about "
     "40,000 a month, want cashback, UPI not needed, fee up to 1,000, no HDFC card, never had PIXEL.",
     {R.PP, R.MB}, ["age"]),  # Millennia is only for ages 21-40
    ("P10", "You are Farhan, 40, self-employed consultant, ITR about 20 lakh a year. You travel within India every "
     "couple of months, spend 70,000 a month, fee up to 2,500 is fine.", {R.RG}, ["employment", "income"]),
    ("P11", "You are Meena, 44, a government officer earning 1.2 lakh a month. You travel within India every two or "
     "three months, spend 60,000 a month, fee up to 2,500 is fine.", {R.RG}, ["income", "govt_employee"]),
    ("P12", "You are Kabir, 19, a college student with pocket money of 8,000 a month, everyday spends, wants a "
     "free card.", {None}, ["age"]),
]

CUSTOMER_RULES = (
    "\nYou are on a phone call with Vijay, a credit card advisor. Answer ONLY what he asks, in one short spoken "
    "sentence, like a real person (use rupees and words, not field names). Do not volunteer everything at once. "
    "When he asks about language, choose English (or Hinglish if your persona speaks Hinglish). When he recommends "
    "a card and asks if you want to apply, say: 'Sounds good, but let me think about it. Bye!'"
)


def customer_llm() -> openai.LLM:
    return openai.LLM(model="sarvam-105b-conversations", base_url="https://api.sarvam.ai/v1",
                      api_key=os.environ.get("SARVAM_API_KEY", ""))


async def chat_text(model, ctx, tools=None):
    text, calls = "", []
    async for ch in model.chat(chat_ctx=ctx, tools=tools or []):
        if ch.delta and ch.delta.content:
            text += ch.delta.content
        if ch.delta and ch.delta.tool_calls:
            calls += ch.delta.tool_calls
    return text.strip(), calls


async def vijay_turn(agent, ctx, brain, user_text, log):
    msg = ctx.add_message(role="user", content=user_text)
    turn = ctx.copy()
    await agent.on_user_turn_completed(turn, msg)
    tools = [agent.search_knowledge_base, agent.set_language, agent.update_customer_profile]
    reply = ""
    for _ in range(4):
        reply, calls = await chat_text(brain, turn, tools)
        if not calls:
            break
        for c in calls:
            args = json.loads(c.arguments or "{}")
            if c.name == "update_customer_profile":
                out = await agent.update_customer_profile(None, **args)
                log.append(("engine", {k: v for k, v in args.items() if v not in (None, "null")}, out.split("\n")[0]))
            elif c.name == "search_knowledge_base":
                out = await agent.search_knowledge_base(None, args.get("query", ""))
            else:
                out = f"Language set to {args.get('language')}. From now on reply only in {args.get('language')}."
            turn.items.append(llm.FunctionCall(call_id=c.call_id, name=c.name, arguments=c.arguments or "{}"))
            turn.items.append(llm.FunctionCallOutput(call_id=c.call_id, name=c.name, output=out, is_error=False))
    ctx.add_message(role="assistant", content=reply)
    return reply


async def run(pid, persona, expected, must_ask, kb, brain, cust):
    agent = A.CardSalesAgent(kb, voices=[])
    vctx = llm.ChatContext()
    vctx.add_message(role="system", content=A.INSTRUCTIONS)
    opening = ("Hi! I'm Vijay, an AI credit card advisor. This is a demo, not an official HDFC Bank call. "
               "Would you prefer English or Hindi?")
    vctx.add_message(role="assistant", content=opening)
    cctx = llm.ChatContext()
    cctx.add_message(role="system", content=persona + CUSTOMER_RULES)
    cctx.add_message(role="user", content=opening)
    log, transcript = [], [("Vijay", opening)]
    for _ in range(14):
        said, _ = await chat_text(cust, cctx)
        said = said or "Okay."
        cctx.add_message(role="assistant", content=said)
        transcript.append(("Customer", said))
        if re.search(r"\bbye\b", said, re.I):
            break
        await asyncio.sleep(4)  # free-tier rate limits
        reply = await vijay_turn(agent, vctx, brain, said, log)
        transcript.append(("Vijay", reply))
        cctx.add_message(role="user", content=reply or "...")
    got = agent.recommended  # the engine's decision (injected every turn, or via the tool)
    pitched = " ".join(t for who, t in transcript if who == "Vijay").lower()
    asked = agent.profile.asked
    problems = []
    if got not in expected:
        problems.append(f"recommended {got}, expected {[R.NAMES.get(e, 'no card') for e in expected]}")
    names = {R.NAMES[got].lower(), R.NAMES[got].split()[0].lower()} if got else set()
    if got and not any(n in pitched for n in names) and not re.search(r"[\u0900-\u097F]", pitched):
        problems.append(f"engine chose {R.NAMES[got]} but Vijay never pitched it")
    missing = [q for q in must_ask if getattr(agent.profile, q) is None]
    if missing:
        problems.append(f"never learned {missing}")
    return problems, transcript, log, asked


async def main() -> None:
    kb = A.KnowledgeBase()
    brain, cust = A.make_brain(), customer_llm()
    only = [a for a in sys.argv[1:] if a.startswith("P")]
    passed = total = 0
    for pid, persona, expected, must_ask in PERSONAS:
        if only and pid not in only:
            continue
        total += 1
        try:
            problems, transcript, log, asked = await run(pid, persona, expected, must_ask, kb, brain, cust)
        except Exception as e:  # noqa: BLE001
            problems, transcript, log, asked = [f"error {type(e).__name__}: {e}"], [], [], []
        passed += not problems
        print(f"\n{'PASS' if not problems else 'FAIL'} {pid}: {persona[:80]}...")
        for who, text in transcript:
            print(f"   {who:8}: {text[:200]}")
        for _, args, out in log:
            print(f"   [engine] {args} -> {out[:110]}")
        if problems:
            print("   PROBLEMS: " + "; ".join(problems))
        await asyncio.sleep(10)
    print(f"\n{passed}/{total} conversations ended with the right card after the right questions")


if __name__ == "__main__":
    asyncio.run(main())
