"""Text-mode end-to-end test of the real agent (tools run for real, no audio).

  uv run scripts/flow_test.py

Checks: no re-asking answered questions, phone validation loop, lead saved once, end_call on bye.
"""
import asyncio
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agent as A  # noqa: E402
from livekit.agents import AgentSession  # noqa: E402

for name in ("livekit.agents", "livekit.plugins.openai", "card-agent"):
    logging.getLogger(name).setLevel(logging.CRITICAL)

TURNS = [
    "English please.",
    "Sure, go ahead.",
    # answers Q1-Q5 in one go: Vijay should NOT ask any of them again
    "I mostly shop online on Amazon and Flipkart, about thirty thousand a month. I want cashback, "
    "I'm fine paying a small fee, and I don't have any credit card yet.",
    "Sounds good. I'd like a callback.",
    "Rahul Sharma, my number is 98765 4321.",           # 9 digits -> must be rejected
    "Sorry, it's 9876543210.",                           # sequence -> must be rejected
    "Okay, it's 98765 01234. Tomorrow 6 pm works.",      # valid
    "Yes, that's correct.",
    "No, that's all. Bye!",
]


async def main() -> None:
    kb = A.KnowledgeBase()
    session = AgentSession(llm=A.make_brain())
    agent = A.CardSalesAgent(kb, voices=[])
    await session.start(agent)
    session.generate_reply(instructions="Say the opening line in English and ask English or Hindi.")
    for text in TURNS:
        await asyncio.sleep(5)  # stay inside the free-tier rate limit
        print(f"\nCUSTOMER: {text}")
        try:
            result = await session.run(user_input=text)
        except Exception as e:  # end_call shuts the session down
            print(f"   (session ended: {type(e).__name__})")
            break
        for ev in result.events:
            item = getattr(ev, "item", None)
            if ev.type == "function_call":
                print(f"   [TOOL] {item.name}({item.arguments})")
            elif ev.type == "function_call_output":
                print(f"   [TOOL RESULT] {item.output[:160]}")
            elif ev.type == "message" and item.role == "assistant":
                print(f"VIJAY: {item.text_content}")
    await asyncio.sleep(1)


asyncio.run(main())
