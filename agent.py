"""HDFC credit card sales voice agent: demo, not affiliated with HDFC Bank.

Model stack:
  Ears   = Sarvam Saaras v4 (Indian-language STT, auto-detects English/Hindi/Hinglish)
           backup: Whisper large-v3-turbo on Groq
  Brain  = gpt-oss-120b (open source) on Groq; backups Qwen3, gpt-oss-20b
  Memory = paraphrase-multilingual-MiniLM-L12-v2 (open source, runs locally) for RAG
  Mouth  = Sarvam Bulbul v4-flash, voice "shubh" Hinglish ads style (Indian English + Hindi)
           backup: Piper TTS (open source, runs locally)
  Line   = LiveKit Agents (open source) + Silero VAD (open source)
If Sarvam is down or out of credits, the backups take over automatically.

Call handling: quiet office background, noise cancellation on the caller's audio,
barge-in, silence nudges (10 s, up to 3, then a polite hang-up), end_call tool,
and deterministic name / Indian mobile number checks before a lead is saved.
"""

import asyncio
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
    AudioConfig,
    BackgroundAudioPlayer,
    BuiltinAudioClip,
    RunContext,
    WorkerOptions,
    cli,
    function_tool,
    get_job_context,
    llm,
    room_io,
    stt,
    tts,
)
from livekit.agents.beta.tools import EndCallTool  # noqa: E402
from livekit.plugins import noise_cancellation, openai, sarvam, silero  # noqa: E402

from kb import KnowledgeBase  # noqa: E402
from piper_voice import PiperTTS  # noqa: E402
from validators import speakable_phone, validate_indian_mobile, validate_name  # noqa: E402

log = logging.getLogger("card-agent")
HERE = pathlib.Path(__file__).parent
GROQ_URL = "https://api.groq.com/openai/v1"
GROQ_KEY = os.environ.get("GROQ_API_KEY", "")
# Shubh, Hinglish "ads" style; pace 1.15 = about 15% faster than default
SARVAM_VOICE = dict(model="bulbul:v4-flash", speaker="shubh_enhi_ads", pace=1.15)
SILENCE_TIMEOUT = 10.0  # seconds of silence before a nudge
MAX_NUDGES = 3          # after this many unanswered nudges, say goodbye and hang up
HISTORY_ITEMS = 10  # keep prompts small: Groq free tier = 8,000 tokens/minute per model
DISPLAY = {
    "MONEYBACK+": "MoneyBack+", "PIXEL GO": "PIXEL Go", "PIXEL PLAY": "PIXEL Play",
    "HDFC UPI RUPAY": "HDFC UPI RuPay", "INFINIA METAL": "INFINIA Metal",
}

VOICE_RULES = """
# Speaking (live voice call): STRICT
- Maximum two short sentences per reply, then stop. Ask exactly ONE question per reply, never two.
- Plain spoken words only: no lists, bold, markdown, emojis or symbols (no asterisks, no ₹, no %). Say "five percent", "one thousand rupees plus GST".
- Never ask again for anything the customer already told you (see "Customer has already said"). Build on it instead.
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
        super().__init__(
            instructions=INSTRUCTIONS,
            tools=[
                EndCallTool(
                    extra_description=(
                        "Also call it when the customer says goodbye, says they are not interested "
                        "and want to stop, or after the lead is saved and they have nothing else. "
                        "Never call it during the opening or while they are still asking questions."
                    ),
                    end_instructions="Say one short, warm goodbye in the current language. Do not ask anything.",
                    ignore_on_enter=True,
                )
            ],
        )
        self.kb = kb
        self.focus: list[str] = []  # cards being discussed, kept across turns
        self.voices = voices  # every TTS that may speak, so set_language can switch all

    async def on_user_turn_completed(
        self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
    ) -> None:
        """RAG: before the brain answers, give it the right knowledge-base chunks (see kb.py)."""
        user_text = new_message.text_content or ""
        if not user_text.strip():
            return
        last_agent = next(
            (i.text_content for i in reversed(turn_ctx.items)
             if getattr(i, "role", None) == "assistant" and i.text_content),
            "",
        )
        said = [i.text_content for i in turn_ctx.items
                if getattr(i, "role", None) == "user" and i.text_content]
        if new_message not in turn_ctx.items:
            said.append(user_text)

        # 1) which card(s) are we talking about? remembered across turns
        self.focus = self.kb.update_focus(self.focus, last_agent, user_text)
        # 2) their fact sheets + matching chunks, filtered to those cards + the right rules
        results = self.kb.retrieve(user_text, focus=self.focus, needs_text=" ".join(said[-6:]))
        log.info("RAG focus=%s hits=%s", self.focus, [r["id"] for r in results])

        turn_ctx.truncate(max_items=HISTORY_ITEMS)
        note = ""
        memory = " | ".join(t.strip() for t in said[:-1])[-900:]
        if memory:
            note += (
                "Customer has already said: " + memory + "\n"
                "Before asking any question, check this list AND the latest message. A question is "
                "answered even if answered indirectly (e.g. 'fine paying a small fee' answers the fee "
                "question; 'no credit card yet' answers the existing-card question). Never ask it again. "
                "If spend category, amount, reward type and fee preference are all known, recommend now.\n\n"
            )
        if self.focus:
            names = ", ".join(DISPLAY.get(c, c.title()) for c in self.focus)
            note += (
                f"Card(s) being discussed: {names}. If the customer says 'it' or 'this card', they mean "
                f"{DISPLAY.get(self.focus[0], self.focus[0].title())}. Answer about a card ONLY from chunks "
                "marked 'about:' that card (or 'general'). Never use one card's numbers for another. If the "
                "fact is not there, say the bank will confirm it.\n\n"
            )
        note += "Retrieved knowledge base. Use ONLY these facts for product details:\n\n" + self.kb.format(results)
        turn_ctx.add_message(role="system", content=note)

    @function_tool
    async def search_knowledge_base(self, context: RunContext, query: str) -> str:
        """Look up verified HDFC card facts or recommendation rules not already provided,
        e.g. a fee, reward rate, eligibility rule, charge or offer. Name the card in the query.

        Args:
            query: What to look up, e.g. "Regalia Gold lounge access conditions".
        """
        focus = self.kb.named_cards(query) or self.focus
        return self.kb.format(self.kb.retrieve(query, focus=focus[:3], needs_text=query))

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
    async def check_contact_details(self, context: RunContext, name: str, phone: str) -> str:
        """Check the customer's name and Indian mobile number with fixed rules BEFORE reading them back.
        Call as soon as you have both. Pass the phone exactly as heard (digits or spoken words).

        Args:
            name: Customer's name as heard.
            phone: Mobile number as heard, e.g. "98765 01234" or "nine eight seven...".
        """
        ok_name, name_out = validate_name(name)
        ok_phone, phone_out = validate_indian_mobile(phone)
        log.info("contact check: name=%s phone=%s", ok_name, ok_phone)
        problems = [m for ok, m in ((ok_name, name_out), (ok_phone, phone_out)) if not ok]
        if problems:
            return ("INVALID. Politely tell the customer: " + " ".join(problems)
                    + " Ask them to repeat only the invalid detail. Do not save the lead.")
        return (f"VALID. Name: {name_out}. Mobile: {speakable_phone(phone_out)}. Read these back "
                "(say the number digit by digit) and ask 'Is that correct?'.")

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
        ok_name, name_out = validate_name(name)
        ok_phone, phone_out = validate_indian_mobile(phone)
        if not (ok_name and ok_phone):  # deterministic guard: never store invalid details
            bad = [m for ok, m in ((ok_name, name_out), (ok_phone, phone_out)) if not ok]
            return "NOT SAVED. " + " ".join(bad) + " Ask the customer to repeat that detail."
        name, phone = name_out, phone_out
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
    """gpt-oss-120b on Groq first. If it is rate-limited (free tier: 8,000 tokens/minute) or slow,
    Sarvam-105B answers (fast, good with Hindi/Hinglish, uses Sarvam credits), then two more
    open-source models on Groq."""
    return llm.FallbackAdapter(
        [
            groq_llm("openai/gpt-oss-120b", reasoning_effort="low"),
            openai.LLM(
                model="sarvam-105b-conversations",
                base_url="https://api.sarvam.ai/v1",
                api_key=os.environ.get("SARVAM_API_KEY", ""),
                temperature=0.4,
                max_completion_tokens=400,
            ),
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

    session = AgentSession(
        vad=vad,
        stt=ears,
        llm=make_brain(),
        tts=mouth,
        user_away_timeout=SILENCE_TIMEOUT,
        turn_handling={
            # Barge-in: the customer can talk over Vijay; he stops within about half a second.
            # A cough or "hmm" that isn't followed by words is treated as a false interruption
            # and Vijay carries on from where he stopped.
            "interruption": {
                "enabled": True,
                "min_duration": 0.4,
                "resume_false_interruption": True,
                "false_interruption_timeout": 1.5,
            },
            "endpointing": {"min_delay": 0.5, "max_delay": 3.0},
        },
    )

    agent = CardSalesAgent(ctx.proc.userdata["kb"], voices=[bulbul, piper])
    await session.start(
        room=ctx.room,
        agent=agent,
        room_options=room_io.RoomOptions(
            # LiveKit noise cancellation on the caller's mic: cleaner transcripts and barge-in
            audio_input=room_io.AudioInputOptions(noise_cancellation=noise_cancellation.BVC()),
        ),
    )

    # Quiet office ambience under the call, soft keyboard while Vijay is thinking
    background = BackgroundAudioPlayer(
        ambient_sound=AudioConfig(BuiltinAudioClip.OFFICE_AMBIENCE, volume=0.25),
        thinking_sound=AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING, volume=0.2),
    )
    await background.start(room=ctx.room, agent_session=session)

    # Silence handling: nudge after 10 s of silence, hang up politely after 3 unanswered nudges
    nudges = 0

    async def handle_silence() -> None:
        nonlocal nudges
        nudges += 1
        if nudges > MAX_NUDGES:
            log.info("no response after %d nudges, ending call", MAX_NUDGES)
            handle = session.generate_reply(
                instructions="The customer has not responded for a while. In the current language, "
                "say in one short sentence that you are ending the call since you can't hear them, "
                "and that they can call back any time. Then stop.",
                tool_choice="none",
            )
            await handle
            session.shutdown()
            await get_job_context().delete_room()  # disconnects the caller's page too
            return
        log.info("silence nudge %d/%d", nudges, MAX_NUDGES)
        handle = session.generate_reply(
            instructions=f"The customer has been silent for {int(SILENCE_TIMEOUT)} seconds "
            f"(check-in {nudges} of {MAX_NUDGES}). In the current language, gently check in with "
            "one short, friendly sentence: ask if they are still there or briefly repeat your last "
            "question in simpler words. Vary the wording; do not repeat a previous check-in.",
            tool_choice="none",
        )
        await handle
        session.reset_away_timer()  # start the next 10 s window

    @session.on("user_state_changed")
    def _on_user_state(ev) -> None:
        nonlocal nudges
        if ev.new_state == "away":
            asyncio.create_task(handle_silence())
        elif ev.new_state == "speaking":
            nudges = 0  # the customer is back

    # Always open in English; the language question comes in the same opening line
    await session.generate_reply(
        instructions="Say the opening line in English: introduce yourself as Vijay, say this is "
        "a demo and not an official HDFC Bank call, and ask whether they prefer English or Hindi.",
        tool_choice="none",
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
