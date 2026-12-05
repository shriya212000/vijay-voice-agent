"""HDFC credit card sales voice agent: demo, not affiliated with HDFC Bank.

Model stack:
  Ears   = Sarvam Saaras v4 (Indian-language STT, auto-detects English/Hindi/Hinglish)
           backup: Whisper large-v3-turbo on Groq
  Brain  = gpt-oss-120b (open source) on Groq; backups Qwen3, gpt-oss-20b
  Memory = paraphrase-multilingual-MiniLM-L12-v2 (open source, runs locally) for RAG
  Mouth  = Sarvam Bulbul v4-flash, voice "shubh" (Indian English + Hindi)
           backup: Piper TTS (open source, runs locally)
  Line   = LiveKit Agents (open source) + Silero VAD (open source)
If Sarvam is down or out of credits, the backups take over automatically.
"""

import datetime
import json
import logging
import os
import pathlib

from dotenv import load_dotenv

load_dotenv(".env")
for _k in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "GROQ_API_KEY", "SARVAM_API_KEY"):
    if os.environ.get(_k):
        os.environ[_k] = os.environ[_k].strip()  # forgive stray spaces in .env

from livekit.agents import (  # noqa: E402
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    RunContext,
    WorkerOptions,
    cli,
    function_tool,
    llm,
    stt,
    tts,
)
from livekit.plugins import openai, sarvam, silero  # noqa: E402

from kb import KnowledgeBase  # noqa: E402
from piper_voice import PiperTTS  # noqa: E402

log = logging.getLogger("card-agent")
HERE = pathlib.Path(__file__).parent
GROQ_URL = "https://api.groq.com/openai/v1"
GROQ_KEY = os.environ.get("GROQ_API_KEY", "")
SARVAM_VOICE = dict(model="bulbul:v4-flash", speaker="shubh_enhi_banking")
HISTORY_ITEMS = 10  # keep prompts small: Groq free tier = 8,000 tokens/minute per model

VOICE_RULES = """
# Speaking (live voice call): STRICT
- Maximum two short sentences per reply, then stop. Ask exactly ONE question per reply, never two.
- Plain spoken words only: no lists, bold, markdown, emojis or symbols (no asterisks, no ₹, no %). Say "five percent", "one thousand rupees plus GST".
- When the customer states a language preference, call set_language immediately.
- English mode: speak English.
- Hindi mode: speak natural, simple conversational Hindi written ONLY in Devanagari script. Write every English or brand word in Devanagari too, e.g. मिलेनिया कार्ड, अमेज़न, फ्लिपकार्ट, कैशबैक, क्रेडिट कार्ड, जीएसटी. Never use Latin letters in Hindi mode.
"""

INSTRUCTIONS = (
    (HERE / "prompt.md").read_text()
    + "\n"
    + (HERE / "kb" / "catalogue.txt").read_text()
    + "\n"
    + VOICE_RULES
)


class CardSalesAgent(Agent):
    def __init__(self, kb: KnowledgeBase, voices: list) -> None:
        super().__init__(instructions=INSTRUCTIONS)
        self.kb = kb
        self.voices = voices  # every TTS that may speak, so set_language can switch all

    async def on_user_turn_completed(
        self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
    ) -> None:
        """RAG: before the brain answers, fetch the most relevant knowledge-base chunks."""
        user_text = new_message.text_content or ""
        if not user_text.strip():
            return
        last_agent = next(
            (i.text_content for i in reversed(turn_ctx.items)
             if getattr(i, "role", None) == "assistant" and i.text_content),
            "",
        )
        exchange = f"{last_agent}\n{user_text}"
        results = self.kb.search(user_text, k=3, boost_text=exchange)
        # Needs profile = everything the customer said so far -> best matching card rules
        said = [i.text_content for i in turn_ctx.items
                if getattr(i, "role", None) == "user" and i.text_content]
        if new_message not in turn_ctx.items:
            said.append(user_text)
        rules = self.kb.best_rules(" ".join(said[-6:]))
        if rules and rules["id"] not in {r["id"] for r in results}:
            results.append(rules)
        log.info("RAG hits: %s", [r["id"] for r in results])
        turn_ctx.truncate(max_items=HISTORY_ITEMS)
        turn_ctx.add_message(
            role="system",
            content="Retrieved knowledge base. Use ONLY these facts for product details:\n\n"
            + self.kb.format(results),
        )

    @function_tool
    async def search_knowledge_base(self, context: RunContext, query: str) -> str:
        """Look up verified HDFC card facts or recommendation rules not already provided,
        e.g. a fee, reward rate, eligibility rule, charge or offer.

        Args:
            query: What to look up, e.g. "Regalia Gold lounge access conditions".
        """
        return self.kb.format(self.kb.search(query, k=3))

    @function_tool
    async def set_language(self, context: RunContext, language: str) -> str:
        """Switch conversation language. Call ONLY when the customer states or changes their language preference, never at any other time.

        Args:
            language: "english" or "hindi".
        """
        lang = "hi" if language.lower().startswith("hi") else "en"
        # Main voice (Sarvam Bulbul) and backup voice (Piper) both switch language.
        # The ears (Saaras) auto-detect the language, so they need no change.
        for voice in self.voices:
            try:
                if isinstance(voice, sarvam.TTS):
                    voice.update_options(target_language_code=f"{lang}-IN")
                else:
                    voice.update_options(language=lang)
            except Exception:
                log.exception("could not switch voice language")
        return f"Language set to {language}. From now on reply only in {language}."

    @function_tool
    async def save_lead(
        self,
        context: RunContext,
        name: str,
        phone: str,
        card_interested: str,
        next_step: str,
        preferred_callback_time: str = "",
        notes: str = "",
    ) -> str:
        """Record the customer's interest (demo only: no real application or callback).
        Call only after explicit consent AND after the customer confirmed the details
        you read back.

        Args:
            name: Customer's name.
            phone: Customer's 10-digit mobile number.
            card_interested: The card they are interested in.
            next_step: "callback" or "application_form".
            preferred_callback_time: When they want a call back, if any.
            notes: Needs, spend profile, objections; anything useful for an advisor.
        """
        ref = "DEMO-" + datetime.datetime.now().strftime("%d%H%M%S")
        lead = {
            "ref": ref,
            "time": datetime.datetime.now().isoformat(timespec="seconds"),
            "name": name,
            "phone": phone,
            "card_interested": card_interested,
            "next_step": next_step,
            "preferred_callback_time": preferred_callback_time,
            "notes": notes,
        }
        with open(HERE / "leads.jsonl", "a") as f:
            f.write(json.dumps(lead, ensure_ascii=False) + "\n")
        log.info("LEAD CAPTURED: %s", json.dumps(lead, ensure_ascii=False))
        return (
            f"Saved with reference {ref}. Tell the customer the reference, the next step, and "
            "that this demo does not start a real application or callback."
        )


def groq_llm(model: str, **extra) -> openai.LLM:
    return openai.LLM(
        model=model,
        base_url=GROQ_URL,
        api_key=GROQ_KEY,
        temperature=0.4,
        max_completion_tokens=400,
        **extra,
    )


def make_brain() -> llm.FallbackAdapter:
    """Three open-source LLMs on Groq. Each has its own free 8,000 tokens/minute budget;
    if one is rate-limited or slow, the next one answers."""
    return llm.FallbackAdapter(
        [
            groq_llm("openai/gpt-oss-120b", reasoning_effort="low"),
            groq_llm("qwen/qwen3.8-27b", extra_body={"reasoning_effort": "none"}),
            groq_llm("openai/gpt-oss-20b", reasoning_effort="low"),
        ],
        attempt_timeout=8.0,
    )


def prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = silero.VAD.load()
    proc.userdata["kb"] = KnowledgeBase()
    proc.userdata["tts"] = PiperTTS(
        voices={"en": "en_US-ryan-medium", "hi": "hi_IN-rohan-medium"}, language="en"
    )


async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()

    vad = ctx.proc.userdata["vad"]
    piper = ctx.proc.userdata["tts"]

    # Ears: Sarvam Saaras (auto language detect), backup Whisper on Groq
    ears = stt.FallbackAdapter(
        [
            sarvam.STT(model="saaras:v4", language="unknown"),
            openai.STT(
                model="whisper-large-v3-turbo",
                base_url=GROQ_URL,
                api_key=GROQ_KEY,
                use_realtime=False,
            ),
        ],
        vad=vad,
    )

    # Mouth: Sarvam Bulbul (Indian voice), backup Piper on the agent's own CPU
    bulbul = sarvam.TTS(target_language_code="en-IN", **SARVAM_VOICE)
    mouth = tts.FallbackAdapter([bulbul, tts.StreamAdapter(tts=piper)])

    session = AgentSession(vad=vad, stt=ears, llm=make_brain(), tts=mouth)

    agent = CardSalesAgent(ctx.proc.userdata["kb"], voices=[bulbul, piper])
    await session.start(room=ctx.room, agent=agent)
    await session.generate_reply(
        instructions="Say the opening line: introduce yourself as Vijay, say this is a demo "
        "and not an official HDFC Bank call, and ask whether they prefer English or Hindi."
    )


if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
            initialize_process_timeout=90,
            num_idle_processes=1,
        )
    )
