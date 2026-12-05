"""Text-only simulation: customer turns -> RAG -> fallback brain -> speech cleaner. Pauses like a human."""
import asyncio, sys, time, os, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agent as A
from livekit.agents import llm
from piper_voice import clean_for_speech
logging.getLogger("livekit.agents").setLevel(logging.CRITICAL)
logging.getLogger("livekit.plugins.openai").setLevel(logging.CRITICAL)

TURNS = {
 "english": ["English please.", "I'm good, sure go ahead.",
   "I mostly shop online, Amazon and Flipkart, maybe thirty thousand a month.",
   "Cashback for sure. And I don't have any credit card yet.",
   "What's the annual fee? Can I avoid paying it?",
   "Hmm, a thousand rupees feels expensive.",
   "Ok, I'd like a callback. Rahul Sharma, 9876543210, tomorrow 6 pm.",
   "Yes, that's correct."],
 "hindi": ["Hindi mein baat karte hain.", "Haan boliye.",
   "मैं ज़्यादातर बाहर खाना खाता हूँ और मूवी देखता हूँ, महीने में चालीस हज़ार तक खर्च होता है।",
   "मुझे लाइफटाइम फ्री कार्ड चाहिए, फीस नहीं देनी।"],
}
async def run(name):
    kb = A.KnowledgeBase(); ag = A.CardSalesAgent(kb); brain = A.make_brain()
    ctx = llm.ChatContext(); ctx.add_message(role="system", content=A.INSTRUCTIONS)
    ctx.add_message(role="assistant", content="Hi! I'm Vijay, an AI credit card advisor. This is a demo, not an official HDFC Bank call. Would you prefer English or Hindi?")
    print(f"\n======== {name.upper()} ========")
    for u in TURNS[name]:
        msg = ctx.add_message(role="user", content=u); turn = ctx.copy()
        await ag.on_user_turn_completed(turn, msg)
        t = time.time(); text = ""; tool = None
        async for ch in brain.chat(chat_ctx=turn, tools=[ag.save_lead, ag.set_language]):
            if ch.delta and ch.delta.content: text += ch.delta.content
            if ch.delta and ch.delta.tool_calls: tool = [(c.name, c.arguments) for c in ch.delta.tool_calls]
        print(f"\nCUSTOMER: {u}\nVIJAY ({time.time()-t:.1f}s): {clean_for_speech(text) or '-'}" + (f"\n   [TOOL CALL] {tool}" if tool else ""))
        ctx.add_message(role="assistant", content=text.strip() or "(tool call)")
        await asyncio.sleep(6)  # a human takes a few seconds to answer
asyncio.run(run(sys.argv[1]))
