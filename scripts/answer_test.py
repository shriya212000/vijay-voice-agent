"""Does Vijay SAY the right numbers? Real LLM, real retrieval, follow-ups without the card name.

  uv run scripts/answer_test.py

Each case: first turn names a card, second turn asks about "it". The answer must contain the
right value (digits or words) and must NOT contain the value of a different card.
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
from livekit.agents import llm  # noqa: E402

for n in ("livekit.agents", "livekit.plugins.openai", "card-agent"):
    logging.getLogger(n).setLevel(logging.CRITICAL)

PCT35 = r"3\.5|three point five|साढ़े तीन|teen point paanch"
PCT2 = r"(?<![\d.])2 ?%|two percent|\bdo percent|दो प्रतिशत|2 प्रतिशत"
RATE375 = r"3\.75|three point seven five|45"
RATE199 = r"1\.99|one point nine nine|23\.88"

CASES = [
    ("Millennia forex", "Tell me about the Millennia card.", "What's the forex markup on that card?", PCT35, PCT2),
    ("Millennia lounge", "Tell me about the Millennia card.", "Is there any lounge access?", r"lounge", r"unlimited"),
    ("Millennia interest", "Tell me about the Millennia card.", "What interest will I pay if I don't clear the full bill?", RATE375, RATE199),
    ("Black Metal interest", "Tell me about the Diners Black Metal card.", "And the interest rate on it?", RATE199, RATE375),
    ("Regalia forex", "Tell me about Regalia Gold.", "What's its forex markup?", PCT2, PCT35),
    ("Regalia lounge", "Tell me about Regalia Gold.", "How many lounge visits do I get?", r"\b3\b|three|60,?000|sixty thousand", r"unlimited"),
    ("Privilege lounge", "Tell me about Diners Club Privilege.", "Does it have lounge access?", r"\b2\b|two|quarter", r"unlimited"),
    ("MoneyBack+ income", "Tell me about MoneyBack plus.", "What minimum income do I need for it?", r"20,?000|twenty thousand", r"12,?000|twelve thousand"),
    ("PIXEL Play income", "Tell me about PIXEL Play.", "What income is needed for this one?", r"25,?000|twenty[- ]five thousand", r"12,?000|twelve thousand"),
    ("UPI RuPay forex", "Tell me about the HDFC UPI RuPay card.", "What's the forex markup on it?", r"confirm|verif|check", PCT35),
    ("Hinglish Regalia", "Regalia Gold ke baare mein batao.", "iska forex markup kitna hai?", PCT2 + r"|दो|\b2\b", PCT35),
    ("Hindi Millennia", "मिलेनिया कार्ड के बारे में बताइए।", "इसका फॉरेक्स मार्कअप कितना है?", PCT35 + r"|साढ़े तीन|3\.5", PCT2),
]


async def ask(agent, ctx: llm.ChatContext, brain, text: str) -> str:
    """One turn exactly like a live call: RAG hook -> LLM -> tool calls -> LLM."""
    msg = ctx.add_message(role="user", content=text)
    turn = ctx.copy()
    await agent.on_user_turn_completed(turn, msg)
    tools = {"search_knowledge_base": agent.search_knowledge_base, "set_language": agent.set_language}
    for _ in range(3):
        reply, calls = "", []
        async for ch in brain.chat(chat_ctx=turn, tools=list(tools.values())):
            if ch.delta and ch.delta.content:
                reply += ch.delta.content
            if ch.delta and ch.delta.tool_calls:
                calls += ch.delta.tool_calls
        if not calls:
            break
        for c in calls:
            args = json.loads(c.arguments or "{}")
            out = (agent.kb.format(agent.kb.retrieve(args.get("query", ""), focus=(agent.kb.named_cards(args.get("query", "")) or agent.focus)[:3], needs_text=args.get("query", "")))
                   if c.name == "search_knowledge_base" else f"Language set to {args.get('language')}.")
            turn.items.append(llm.FunctionCall(call_id=c.call_id, name=c.name, arguments=c.arguments or "{}"))
            turn.items.append(llm.FunctionCallOutput(call_id=c.call_id, name=c.name, output=out, is_error=False))
    ctx.add_message(role="assistant", content=reply.strip())
    return reply.strip()


async def main() -> None:
    kb = A.KnowledgeBase()
    passed = 0
    brain = A.make_brain()
    for name, first, follow, want, wrong in CASES:
        agent = A.CardSalesAgent(kb, voices=[])
        ctx = llm.ChatContext()
        ctx.add_message(role="system", content=A.INSTRUCTIONS)
        ctx.add_message(role="assistant", content="Hi! I'm Vijay, an AI credit card advisor. This is a demo, "
                        "not an official HDFC Bank call. Would you prefer English or Hindi?")
        hindi = bool(re.search(r"[\u0900-\u097F]|batao", first))
        try:
            await ask(agent, ctx, brain, "Hindi please." if hindi else "English please.")
            await asyncio.sleep(7)
            await ask(agent, ctx, brain, first)
            await asyncio.sleep(7)  # stay inside free-tier limits
            answer = await ask(agent, ctx, brain, follow)
        except Exception as e:  # noqa: BLE001
            answer = f"(error: {type(e).__name__}: {e})"
        ok = bool(re.search(want, answer, re.I)) and not re.search(wrong, answer, re.I)
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:20} focus={agent.focus}\n      Q: {follow}\n      A: {answer[:230]}")
        await asyncio.sleep(7)
    print(f"\n{passed}/{len(CASES)} answers correct")


asyncio.run(main())
