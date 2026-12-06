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
import re
import logging
import os
import pathlib
from typing import Literal, Optional, Union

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

import recommender as reco  # noqa: E402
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
        self.profile = reco.Profile()  # what we know about the customer (filled by update_customer_profile)
        self.recent_user_text = ""  # customer's latest words: evidence check for profile fields
        self.recommended: str | None = None  # card the engine recommended (pitched once)

    async def on_user_turn_completed(
        self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
    ) -> None:
        """RAG: before the brain answers, give it the right knowledge-base chunks (see kb.py)."""
        user_text = new_message.text_content or ""
        if not user_text.strip():
            return
        self.recent_user_text = (self.recent_user_text + " | " + user_text)[-600:]
        last_agent = next(
            (i.text_content for i in reversed(turn_ctx.items)
             if getattr(i, "role", None) == "assistant" and i.text_content),
            "",
        )
        said = [i.text_content for i in turn_ctx.items
                if getattr(i, "role", None) == "user" and i.text_content]
        if new_message not in turn_ctx.items:
            said.append(user_text)

        # 0) recommendation engine: record clear yes/no answers deterministically, get its next step
        filled = reco.auto_fill(self.profile, user_text)
        self.parsed_this_turn = set(filled)  # read straight from the customer's words: the LLM may not overwrite
        self.parsed_ever = getattr(self, "parsed_ever", set()) | set(filled)
        step = reco.next_step(self.profile) if self.profile.need else None
        if not self.profile.need and len(said) >= 2:  # greeting done: discovery must start with the need question
            step = reco.next_step(self.profile)
        if step and step["action"] == "recommend" and not self.recommended:
            self.recommended = step["card"]
            self.focus = [step["card"]] + [c for c in self.focus if c != step["card"]][:2]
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
                "question; 'no credit card yet' answers the existing-card question). Never ask it again.\n\n"
            )
        if self.focus:
            names = ", ".join(DISPLAY.get(c, c.title()) for c in self.focus)
            note += (
                f"Card(s) being discussed: {names}. If the customer says 'it' or 'this card', they mean "
                f"{DISPLAY.get(self.focus[0], self.focus[0].title())}. Answer about a card ONLY from chunks "
                "marked 'about:' that card (or 'general'). Never use one card's numbers for another. If the "
                "fact is not there, say the bank will confirm it.\n\n"
            )
        known = {k: v for k, v in vars(self.profile).items() if k != "asked" and v is not None}
        note += (
            f"Recommendation engine profile so far: {known or 'nothing yet'}"
            + (f" (just recorded from the latest message: {filled})" if filled else "") + ". "
            "If the latest message reveals anything NEW about needs, spend, UPI, travel, fees, income, existing "
            "HDFC or PIXEL cards, invitation or debt trouble that is not in this profile, call "
            "update_customer_profile first and follow its answer. Otherwise follow the ENGINE line below.\n"
        )
        slot_now = step.get("slot") if step and step["action"] == "ask" else None
        self.same_slot_turns = getattr(self, "same_slot_turns", 0) + 1 if slot_now and slot_now == getattr(self, "last_slot", None) else 0
        self.last_slot = slot_now
        if self.same_slot_turns >= 1:
            note += (f"IMPORTANT: the engine is still waiting for '{slot_now}'. If the customer's latest message answers it, "
                     f"in any language, you MUST call update_customer_profile with that field now, before you reply. If it "
                     "does not, ask that one question again briefly, offering the options. Do not ask anything else and do "
                     "not repeat what they already told you.\n")
        if step and step["action"] == "recommend" and self.recommended and self.recommended != step["card"]:
            self.recommended = step["card"]  # new information changed the best card
        if step:
            if step["action"] == "recommend" and len(said) > 0 and self.recommended == step["card"] and \
                    reco.NAMES[step["card"]] in last_agent:
                alt = step.get("trade_off")
                note += (f"ENGINE: you already recommended {reco.NAMES[step['card']]}. Answer the customer's "
                         "question or objection briefly; do not re-pitch or repeat earlier sentences; move to the close. "
                         "If they ask for another option, "
                         + (f"the only alternative you may offer is {reco.NAMES[alt]} (the engine's trade-off). "
                            if alt else f"say {reco.NAMES[step['card']]} is the best match for what they told you. ")
                         + "If they repeat the same point, do not repeat your answer: ask one short question about what "
                         "is still missing for them. "
                         + "Never suggest any other card yourself. If they tell you something NEW about their needs, "
                         "fees or eligibility, call update_customer_profile and follow its answer.\n\n")
            elif step["action"] == "stop" and getattr(self, "stop_told", False):
                note += ("ENGINE: you have ALREADY explained that no card fits. Do not explain it again. Help with what "
                         "the customer asks now: if they want a callback or advisor, take their name and mobile and use "
                         "the callback tools; if they want to end, close politely.\n\n")
            else:
                if step["action"] == "stop":
                    self.stop_told = True
                note += "ENGINE: " + reco.describe(step) + (
                    " The engine has NOT recommended yet: do not suggest or name any card as a fit."
                    if step["action"] == "ask" else "") + "\n\n"
        else:
            note += "\n"
        note += "Retrieved knowledge base. Use ONLY these facts for product details:\n\n" + self.kb.format(results)
        turn_ctx.add_message(role="system", content=note)

    @function_tool
    async def update_customer_profile(
        self,
        context: RunContext,
        need: Optional[Union[Literal["everyday", "groceries", "online_shopping", "dining", "travel", "upi", "premium"], str]] = None,
        monthly_spend_rupees: Optional[Union[float, str]] = None,
        upi_must: Optional[Union[bool, str]] = None,
        reward: Optional[Union[Literal["cashback", "points", "personalised", "lifestyle", "simple"], str]] = None,
        travel_scope: Optional[Union[Literal["domestic", "international"], str]] = None,
        travel_frequency: Optional[Union[Literal["occasional", "regular", "frequent"], str]] = None,
        fee: Optional[Union[Literal["ltf", "low", "mid", "premium"], str]] = None,
        income_rupees: Optional[Union[float, str]] = None,
        income_period: Optional[Union[Literal["monthly", "yearly"], str]] = None,
        age_years: Optional[Union[int, str]] = None,
        employment: Optional[Union[Literal["salaried", "self_employed"], str]] = None,
        government_employee: Optional[Union[bool, str]] = None,
        has_hdfc_card: Optional[Union[bool, str]] = None,
        ever_had_pixel: Optional[Union[bool, str]] = None,
        wants_app_managed: Optional[Union[bool, str]] = None,
        premium_fee_ok: Optional[Union[bool, str]] = None,
        infinia_invitation: Optional[Union[bool, str]] = None,
        debt_trouble: Optional[Union[bool, str]] = None,
    ) -> str:
        """Card recommendation engine. Call it during discovery EVERY time the customer reveals
        something about themselves; pass only what they just told you (leave the rest empty).
        It returns the next question to ask, or the card to recommend. Always follow it.

        Args:
            need: Main spend: everyday (daily bills, fuel, general), groceries (kirana, household,
                supermarket), online_shopping (Amazon, Flipkart, Myntra, Swiggy, Zomato), dining
                (restaurants, movies, entertainment), travel (flights, hotels), upi (scans QR codes
                to pay), premium (luxury lifestyle, golf, concierge).
            monthly_spend_rupees: Monthly card spend in rupees exactly as stated, e.g. 35000 (not income).
            upi_must: True if paying by UPI QR on the credit card is a must.
            reward: cashback, points, personalised (choose own categories), lifestyle (privileges,
                lounges), simple (no-fuss basic card).
            travel_scope: domestic (within India) or international.
            travel_frequency: occasional (1-2 trips a year), regular (every few months),
                frequent (almost every month).
            fee: ltf (lifetime free only), low (up to about 1,000 rupees a year), mid (up to about
                2,500), premium (fine with high fees for top benefits).
            income_rupees: Income amount in rupees exactly as stated, e.g. 90000 or 1800000.
            income_period: monthly (salary) or yearly (ITR, CTC, per annum).
            age_years: Customer's age in years.
            employment: salaried or self_employed.
            government_employee: True if a government / PSU employee, False if private sector.
            has_hdfc_card: True if they already hold an HDFC Bank credit card.
            ever_had_pixel: True if they ever held an HDFC PIXEL card.
            wants_app_managed: True if they want to manage the card fully in a mobile app.
            premium_fee_ok: True if fine with about 10,000 rupees a year for premium benefits.
            infinia_invitation: True if HDFC Bank invited them for INFINIA.
            debt_trouble: True if they struggle to repay existing loans or card dues.
        """
        def clean(v):  # LLMs sometimes send "null" / "" / "40k" instead of a value or a number
            return None if v is None or str(v).strip().lower() in reco.NULLS | {""} else v

        def rupees(v):
            v = clean(v)
            if v is None:
                return None
            try:
                return float(str(v).replace(",", ""))
            except ValueError:
                return reco.parse_amount(str(v))

        monthly_spend_rupees, income_rupees = rupees(monthly_spend_rupees), rupees(income_rupees)
        age_years, income_period, employment = clean(age_years), clean(income_period), clean(employment)
        given = dict(
            need=need, spend=reco.amount_band(float(monthly_spend_rupees), "spend") if monthly_spend_rupees else None,
            upi_must=upi_must, reward=reward, travel_scope=travel_scope,
            travel_freq=travel_frequency, fee=fee, has_hdfc=has_hdfc_card, employment=employment,
            govt_employee=government_employee,
            prior_pixel=ever_had_pixel, digital_first=wants_app_managed, premium_ok=premium_fee_ok,
            infinia_invite=infinia_invitation, debt_stress=debt_trouble,
        )
        if income_rupees:
            amount = float(income_rupees)
            text = "per year" if income_period == "yearly" else ("per month" if income_period == "monthly" else "")
            given["income"] = reco.amount_band(
                reco.monthly_income(amount, text, employment or self.profile.employment), "income")
        if age_years:
            given["age"] = reco.parse_age(str(age_years)) or None
        last_asked = self.profile.asked[-1] if self.profile.asked else None
        given = {k: v for k, v in given.items() if v is not None and str(v).strip().lower() not in reco.NULLS}
        unheard = [k for k in given if not reco.has_evidence(k, self.recent_user_text[-300:], last_asked)]
        given = {k: v for k, v in given.items()
                 if k not in getattr(self, "parsed_this_turn", set()) or getattr(self.profile, k) is None}
        latest = self.recent_user_text.split(" | ")[-1]
        for k in ("spend", "income"):  # amounts: trust the deterministic parser over the LLM's arithmetic
            words = reco.INCOME_WORDS if k == "income" else reco.SPEND_WORDS
            if k in given and (re.search(words, latest, re.I) or last_asked == k):
                parsed = reco.parse_answer(k, latest, employment or self.profile.employment)
                if parsed:
                    given[k] = parsed
        if given.get("has_hdfc") is True and (re.search(reco.NO, latest, re.I) or not (
                last_asked == "has_hdfc" or re.search(reco.HAS_HDFC_YES, latest, re.I))):
            given.pop("has_hdfc")  # e.g. "no INFINIA invitation" is not "I hold an HDFC card"
        for k in ("has_hdfc", "prior_pixel"):  # card-holding answers read by the parser stay as the customer said them
            if k in given and k in getattr(self, "parsed_ever", set()):
                given.pop(k)
        if "spend" in given and reco.income_only(latest):
            given.pop("spend")  # the customer gave a salary, not a spend figure
        bad = self.profile.update(**{k: v for k, v in given.items() if k not in unheard})
        step = reco.next_step(self.profile)
        log.info("RECO profile=%s step=%s", {k: v for k, v in vars(self.profile).items() if v is not None},
                 step.get("card") or step.get("slot") or step["action"])
        out = reco.describe(step)
        if unheard:
            out = f"(Not recorded, the customer has not said this yet: {unheard}. Never guess.) " + out
        if bad:
            out = f"(Ignored unknown values: {bad}.) " + out
        if step["action"] == "recommend":
            card = step["card"]
            self.recommended = card
            self.focus = [card] + [c for c in self.focus if c != card][:2]
            facts = self.kb.retrieve(reco.NAMES[card], focus=[card], needs_text="")
            out += "\n\nFacts for the pitch:\n" + self.kb.format(facts)
        return out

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


def sarvam_llm() -> openai.LLM:
    return openai.LLM(
        model="sarvam-105b-conversations",
        base_url="https://api.sarvam.ai/v1",
        api_key=os.environ.get("SARVAM_API_KEY", ""),
        temperature=0.4,
        max_completion_tokens=400,
    )


def make_brain() -> llm.FallbackAdapter:
    """Sarvam-105B first: fast, strong in Hindi/Hinglish, reliable tool calls, no daily token cap on
    paid credits. Backups: gpt-oss-120b on Groq (free tier caps at 200k tokens/day and 8k/minute),
    then two smaller open-source models on Groq."""
    return llm.FallbackAdapter(
        [
            sarvam_llm(),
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
