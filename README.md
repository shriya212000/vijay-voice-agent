# Vijay: real-time voice agent for credit card sales

**▶ Talk to it live:** https://shriyapati385579-vijay-card-advisor.static.hf.space/
(Use Chrome, click **Start call** and allow the microphone.)

Vijay is an AI voice advisor that understands a customer's spending, recommends the best-fit card from a catalogue of 10 non-co-branded HDFC Bank credit cards, explains fees, rewards and eligibility, handles objections, answers FAQ questions, and captures interest for a callback or application. It speaks **English and Hindi**.

> Independent demo built for an interview assignment. Not affiliated with or endorsed by HDFC Bank. No real application or callback is created. Product data comes from the provided product and FAQ documents.

**Architecture slide (PowerPoint):** [docs/Vijay-Architecture.pptx](docs/Vijay-Architecture.pptx)

## What it handles

| Scenario | How |
|---|---|
| Pitch a card based on needs and profile | A deterministic recommendation engine (`recommender.py`) decides which question to ask next and which card to recommend. It asks the follow-ups a good advisor would (everyday → "is UPI a must?"; travel → "domestic or international? how often?"; PIXEL → "do you already have an HDFC card? ever held PIXEL?"; premium → "INFINIA invitation?", "is a 10,000 fee okay?"), checks published eligibility (age, salaried or self-employed, monthly salary or ITR, government vs private for Regalia Gold), applies the rulebook's hard gates, and only then recommends one card with reasons. Tested on 26,000+ simulated customers (0 rule violations, also with partial answers), 50 hand-written personas (50/50), 55 English/Hinglish/Hindi answer-parsing cases, and 100 full LLM-vs-LLM conversations with random customers (88–91/100 in the latest rounds; most remaining misses are the simulated customer misstating its own facts) |
| Explain features, fees, rewards, eligibility | RAG with card focus: remembers which card is being discussed, filters out other cards' facts; a verified fee table is always in context. Tested on 140 retrieval cases + 12 live answers |
| Handle objections | Prompt playbook plus FAQ retrieval (fees, waivers, interest, lifetime-free vs waiver, …) |
| Capture interest and details | `check_contact_details` runs fixed rules on the name and Indian mobile number (10 digits, starts 6-9, no dummy or sequence numbers, spoken digits in English/Hindi understood), then read-back, then `save_lead` (which re-checks) |
| Answer FAQ questions | 109 FAQ entries retrieved semantically (works in Hindi and Hinglish too) |

## Call experience

- Opens in English, then asks English or Hindi.
- Quiet office ambience in the background (soft typing while Vijay thinks).
- Barge-in: talk over Vijay any time; LiveKit noise cancellation (BVC) cleans the caller's audio.
- Silence: after 10 s Vijay checks in; after 3 unanswered check-ins he says goodbye and hangs up.
- Hangs up on its own (`end_call`) when the customer says bye or is done; the page shows "Call ended".
- Never re-asks a question: every turn carries a short list of what the customer already said.

## Architecture

**Full note with diagram: [ARCHITECTURE.md](ARCHITECTURE.md)**

```
Browser (HF Static Space) ──WebRTC──► LiveKit Cloud ──► Vijay agent (LiveKit Cloud, us-east)
                                                         ├─ Silero VAD: turn-taking, barge-in
                                                         ├─ Sarvam Saaras v4: speech → text (backup: Whisper on Groq)
                                                         ├─ RAG: multilingual MiniLM, local, 131 chunks
                                                         ├─ Sarvam-105B → gpt-oss-120b (Groq) → Qwen3 → gpt-oss-20b: brain + tools
                                                         └─ Sarvam Bulbul v4-flash: text → speech (backup: Piper, local)
```

| Job | Model |
|---|---|
| Speech-to-text | **Sarvam Saaras v4** (auto-detects English / Hindi / Hinglish); backup Whisper large-v3-turbo on Groq |
| LLM | Sarvam-105B (`sarvam-105b-conversations`); fallbacks gpt-oss-120b, Qwen3, gpt-oss-20b on Groq |
| Retrieval embeddings | paraphrase-multilingual-MiniLM-L12-v2 (local, ONNX) |
| Text-to-speech | **Sarvam Bulbul v4-flash**, voice `shubh_enhi_ads` (Hinglish), pace 1.15; backup Piper `hi_IN-rohan` / `en_US-ryan` (local) |
| Voice activity detection | Silero VAD |
| Real-time framework | LiveKit Agents |

## Repository layout

```
agent.py          Voice agent: pipeline, RAG hook, tools (update_customer_profile, save_lead, set_language, search_knowledge_base, ...)
recommender.py    Recommendation engine: customer profile, next question, eligibility gates, scoring, trade-offs
kb.py             Knowledge base: chunking + hybrid retrieval (semantic + card-name boost + needs-profile rules)
piper_voice.py    LiveKit TTS adapter for Piper (local backup voice)
prompt.md         Sales persona, conversation flow and hard rules
kb/               Knowledge base: product_features.txt, faq.txt, rules.txt, catalogue.txt
web/index.html    Call page: start/end/mute, live agent state, live transcript
server.py         Optional local web server with its own token endpoint
validators.py     Deterministic name and Indian mobile number checks
scripts/rag_test.py   Retrieval test: 100 cases (tests/rag_cases.py) + 40 held-out (tests/rag_holdout.py)
scripts/answer_test.py  Live LLM answers checked for right / wrong-card numbers
scripts/flow_test.py  Text-mode end-to-end test of the real agent (tools run for real)
scripts/simulate.py   Text-only conversation simulator
scripts/reco_test.py  Engine stress test: 1,120 exhaustive + N random simulated customers vs 10 rulebook invariants
scripts/persona_test.py  50 hand-written personas (tests/reco_personas.py) with the expected card
scripts/conversation_test.py  Real Vijay vs an LLM playing the customer; checks card + questions asked
scripts/random_conversations.py  100 random customers (English/Hinglish/Hindi) vs real Vijay; checks card, recorded answers, loops
scripts/parse_test.py  Answer parser cases: amounts in words, Hindi numbers, yes/no, salary vs spend vs fee
Dockerfile        Container used by LiveKit Cloud (`lk agent create` / `lk agent deploy`)
```

## Run it yourself

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), a free [LiveKit Cloud](https://cloud.livekit.io) project, a free [Groq](https://console.groq.com) API key and a [Sarvam](https://dashboard.sarvam.ai) API key.

```bash
cp .env.example .env            # fill in LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET, GROQ_API_KEY, SARVAM_API_KEY
uv sync
mkdir -p voices && cd voices && for v in en/en_US/ryan/medium/en_US-ryan-medium hi/hi_IN/rohan/medium/hi_IN-rohan-medium; do n=$(basename $v); curl -sfLO https://huggingface.co/rhasspy/piper-voices/resolve/main/$v.onnx; curl -sfLO https://huggingface.co/rhasspy/piper-voices/resolve/main/$v.onnx.json; done; cd ..
uv run agent.py download-files
uv run agent.py start           # the agent joins any new room in your LiveKit project
uv run server.py                # call page at http://localhost:7860
```

Test without a microphone: `uv run scripts/rag_test.py` (100 retrieval cases; `--holdout` for 40 unseen ones), `uv run scripts/answer_test.py` (live answers), `uv run scripts/flow_test.py` (full flow with tools), `uv run validators.py` (phone/name rules).

## Deploy

- **Agent:** `lk agent create --region us-east --secrets GROQ_API_KEY=... --secrets SARVAM_API_KEY=...` (later updates: `lk agent deploy`)
- **Web page:** any static host. Here: a Hugging Face Static Space, using LiveKit Cloud's development token server for room tickets (set `TOKEN_SERVER_ID` in `web/index.html`).

## Known limitations (demo)

- Free-tier rate limits: best for one or two simultaneous calls. Fallback models absorb short bursts.
- If Sarvam is unavailable or out of credits, the agent automatically falls back to Whisper (ears) and Piper (voice), which keeps calls working but with a less natural voice.
- The development token server is for demos; production needs an authenticated token endpoint.
- Leads are written to agent logs and a local file, not a CRM.
