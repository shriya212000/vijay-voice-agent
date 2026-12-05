# Architecture: Vijay, a real-time voice agent for credit card sales

**Live demo:** https://shriyapati385579-vijay-card-advisor.static.hf.space/

## 1. The big picture

```mermaid
flowchart LR
    subgraph Browser["Customer's browser (Hugging Face Static Space)"]
        UI["Call page<br/>index.html + livekit-client"]
    end

    TS["LiveKit token server<br/>(issues a room ticket)"]
    SFU["LiveKit Cloud<br/>real-time audio (WebRTC)"]

    subgraph Agent["Vijay agent: LiveKit Cloud, us-east, 2 vCPU / 4 GB"]
        VAD["Silero VAD<br/>+ turn detection"]
        RAG["RAG retriever<br/>multilingual MiniLM (local)<br/>131 chunks"]
        RECO["Recommendation engine<br/>(rules, no AI)<br/>next question · gates · card"]
        TOOLS["Tools<br/>update_customer_profile · check_contact_details<br/>save_lead · set_language · end_call<br/>search_knowledge_base"]
        PIPER["Backups: Piper TTS (local)<br/>+ Whisper on Groq"]
    end

    subgraph Sarvam["Sarvam AI (Indian-language voice models)"]
        STT["Saaras v4<br/>speech → text<br/>auto-detects English / Hindi"]
        TTS["Bulbul v4-flash<br/>text → speech<br/>voice: shubh"]
    end

    subgraph Brain["LLM"]
        LLM["Sarvam-105B<br/>fallback (Groq): gpt-oss-120b → Qwen3 → gpt-oss-20b"]
    end

    UI -- "1. get ticket" --> TS
    UI <-- "2. mic audio / agent voice + live transcript" --> SFU
    SFU <--> VAD
    VAD -- "customer finished speaking" --> STT
    STT -- text --> RAG
    STT -- text --> RECO
    RAG -- "text + top facts" --> LLM
    RECO -- "next question or card" --> LLM
    TOOLS <--> RECO
    LLM <--> TOOLS
    LLM -- "reply text (streamed)" --> TTS
    TTS -- audio --> SFU
    STT -. "if Sarvam fails" .-> PIPER
    TTS -. "if Sarvam fails" .-> PIPER
```

## 2. One conversation turn, step by step

| # | What happens | Component | Typical time |
|---|---|---|---|
| 1 | Customer speaks; audio streams over WebRTC | LiveKit Cloud | real time |
| 2 | Detects that the customer stopped talking (handles barge-in: if the customer talks over Vijay, he stops) | Silero VAD + LiveKit turn handling | ~0.5 s of silence |
| 3 | Speech → text, streamed while the customer talks (English, Hindi, Hinglish, auto-detected) | Sarvam Saaras v4 (backup: Whisper on Groq) | ~0.3 s after they stop |
| 4 | Finds the most relevant facts: top-3 semantic matches + the fact sheet of any card named + the card rules that best match the customer's needs so far | Local multilingual embeddings (fastembed / ONNX) | ~5 ms |
| 5 | Recommendation engine updates the profile and picks the next question or card (deterministic) | `recommender.py` | <1 ms |
| 6 | Decides what to say, or calls a tool | Sarvam-105B (auto-fallback to gpt-oss-120b, Qwen3, gpt-oss-20b on Groq) | ~0.3–1 s |
| 7 | Text → speech, streamed as the reply is written | Sarvam Bulbul v4-flash (backup: Piper on the agent's CPU) | ~0.2 s to first audio |

## 3. Which model does what, and why

| Job | Model | Why this one |
|---|---|---|
| Speech-to-text | **Sarvam Saaras v4** | Built for Indian languages and accents; handles Hinglish code-mixing; auto-detects the language, so the customer can switch mid-call; streaming over WebSocket |
| STT backup | **Whisper large-v3-turbo** (open source), served by Groq | Used automatically by LiveKit's `stt.FallbackAdapter` if Sarvam errors or times out |
| Brain (LLM) | **Sarvam-105B** (`sarvam-105b-conversations`) | Indian-language model, strong in Hindi/Hinglish, reliable tool calling, fast. Moved to first place after the Groq free tier hit its 200k tokens/day cap during testing and live calls paid a failed-request delay on every turn |
| Brain backups | **gpt-oss-120b** → **Qwen3** → **gpt-oss-20b** (open source, on Groq) | Used automatically by LiveKit's `llm.FallbackAdapter` if Sarvam errors or takes longer than 8 s |
| Knowledge retrieval | **paraphrase-multilingual-MiniLM-L12-v2** (open source, runs locally) | Understands queries in English, Hindi and Hinglish ("mujhe cashback chahiye" → Millennia); no API key; ~5 ms per search |
| Text-to-speech | **Sarvam Bulbul v4-flash**, voice `shubh_enhi_ads` (Hinglish), pace 1.15 | Natural Indian-English and Hindi voice in one speaker; pronounces Hinglish and card names correctly; ~0.2 s to first audio |
| TTS backup | **Piper** (open source, runs locally) | Free and local; `tts.FallbackAdapter` switches to it if Sarvam fails or credits run out |
| Voice activity / turns | **Silero VAD** (open source) | Detects speech start and stop, enabling natural turn-taking and interruptions |
| Real-time transport | **LiveKit Agents** (open source) + LiveKit Cloud | WebRTC audio, agent hosting, interruption handling, transcripts to the browser |

**Running cost:** Sarvam credits for voice (a few rupees per call); everything else is open source on free tiers. If Sarvam is unavailable, the free backups keep the agent talking.

## 4. Knowledge base and RAG design

The two source documents are converted into **131 retrieval chunks**:

| Source | Chunks | Used for |
|---|---|---|
| `kb/product_features.txt` (product features & SOC doc) | 1 per card + common charges | Fees, rewards, eligibility, charges |
| `kb/faq.txt` (FAQ doc) | 1 per Q&A (109) | Customer questions and objections |
| `kb/rules.txt` (recommendation rulebook, Section 6) | 1 per card + segments | Which card fits which customer |
| `kb/catalogue.txt` | always in the prompt | 10-card fee and waiver table, so a fee can never be guessed |

Every chunk is tagged with the card it states facts about (from the FAQ id, e.g. `MILLENNIA-06`, or the cards a general FAQ quotes); general chunks have no tag.

**Retrieval each turn (`kb.retrieve`, run in `on_user_turn_completed` before the LLM answers):**
1. **Card focus.** The cards being discussed are remembered across turns: whatever the customer just named, then whatever Vijay just named, then what was already in focus (max 3). So "what's the forex markup on *that card*?" still means the card pitched two turns ago. Their fact sheets are always given to the LLM.
2. **Card filter.** Two more chunks are found by meaning (multilingual embeddings, with a small glossary for Indian jargon such as CIBIL → credit score, EMI, *maaf* → waiver). While cards are in focus, any chunk about a *different* card is dropped, so another card's numbers can never be mixed in.
3. **Rules at the right time.** While needs are being discovered (no card yet, or the customer asks for "another / cheaper / different" option), the best-matching card's recommendation rules are added. They are scored by need keywords from the rulebook's segments (English, Hindi, Hinglish; negations like "I don't travel" are skipped) plus meaning. Once a card is in focus, only that card's rules are given.
4. **Labelled context.** Each chunk is labelled `about: <card>`, and the LLM is told which card "it" refers to and to say "the bank will confirm" rather than use another card's figure.

**Retrieval test results** (`uv run scripts/rag_test.py`):

| Test set | Old retrieval | New retrieval |
|---|---|---|
| 100 cases: named facts, follow-ups without the card name, comparisons, card switches, needs discovery, general FAQs, Hindi/Hinglish | 57/100 (follow-ups 3/20) | **100/100** |
| 40 held-out cases written after the fix, never used for tuning | 33/40 | **40/40** (39/40 before the jargon glossary) |
| 12 live LLM answers checked for the right number and *absence* of a similar card's number (`scripts/answer_test.py`) | – | **12/12** |

## 5. Recommendation engine

The LLM is good at understanding people; it is not reliable at applying ten cards' eligibility rules every time. So the work is split:

- **The LLM listens** and maps what the customer says to a profile (`update_customer_profile` tool): need, monthly spend (rupees), UPI must, reward style, travel scope and frequency, fee tolerance, age, salaried or self-employed, government or private, income (rupees, monthly or yearly), existing HDFC card, ever held PIXEL, wants app-managed, premium fee okay, INFINIA invitation, debt trouble. Amounts are banded by the engine, not the LLM.
- **The engine decides** (`recommender.py`, plain Python, no AI):
  1. Basics: need → monthly spend.
  2. Need-specific follow-ups: everyday / groceries / online / dining → "is UPI on the card a must?"; everyday / groceries / online → cashback, points, choose-your-own or simple; travel → domestic or international, how often; premium → INFINIA invitation.
  3. Fee tolerance: lifetime-free / up to ₹1,000 / up to ₹2,500 / premium.
  4. Rank cards: first cards that serve the need (and do UPI when it is a must), then a score on spend band, reward style, travel pattern, 2% vs 3.5% forex, app preference.
  5. Hard gates (never broken): fee limit; PIXEL not for existing HDFC or former PIXEL holders; UPI RuPay only with an HDFC card and a UPI need; INFINIA only with an invitation; Black Metal only for a premium travel need + premium fee + high spend; no card at all for customers struggling with debt.
  6. Published eligibility from the fact sheets, checked before every card except UPI RuPay (existing cardholders) and INFINIA (invitation):

     | Card | Salaried (net monthly) | Self-employed (ITR / year) | Age |
     |---|---|---|---|
     | Freedom, PIXEL Go | > ₹12,000 | > ₹6 lakh | 21–60 salaried, 21–65 self-employed |
     | MoneyBack+ | > ₹20,000 | > ₹6 lakh | same |
     | PIXEL Play | ₹25,000 | > ₹6 lakh | same |
     | Millennia | > ₹35,000 | > ₹6 lakh | **21–40** |
     | Diners Club Privilege | ₹35,000 | > ₹6 lakh | 21–60 / 21–65 |
     | Regalia Gold | > ₹1 lakh government, > ₹1.5 lakh private | > ₹18 lakh | 21–60 / 21–65 |
     | Diners Club Black Metal | > ₹2.5 lakh | > ₹30 lakh | 21–60 / 21–65 |

     Not eligible → an honest, specific answer: under 21 → add-on card on a parent's card; low income → PIXEL Play's FD-backed option (bank confirms). Every pitch says checks are preliminary; final approval is the bank's.
  7. Before recommending the top card, ask its prerequisites (PIXEL → HDFC card? PIXEL before?; Black Metal → fee okay?, invitation; Regalia Gold at ₹1–1.5 lakh salary → government or private?; all → age, salaried/self-employed, income). If an answer blocks it, the next card is considered.
  8. Ask an optional question only if some answer to it would change the winner (value of information), so customers get 4–9 questions, not a fixed form.
  9. Recommend one card with reasons, must-say caveats (e.g. "lifetime-free only under the current campaign, bank confirms") and one alternative. If nothing within the fee limit serves the need, it offers the honest trade-off ("Regalia Gold fits travel better but costs ₹2,500").
- **Partial answers:** the customer may answer only part of a question or volunteer other facts at once; whatever is said is recorded, and every still-missing fact is asked separately before any card is named (Vijay is told "the engine has NOT recommended yet: do not name any card").
- **Guards against the LLM:** an eligibility answer is recorded only if the engine just asked it or the customer's own words mention it (stops the LLM inventing "no HDFC card" and skipping the PIXEL check); the answer to the engine's own question is parsed without the LLM (yes/no in English, Hinglish and Devanagari; amounts like "40k", "1.5 lakh", "12 LPA", "बीस हज़ार"; age; salaried/self-employed; fee; reward; travel); and the engine's current instruction (next question or card) is injected into every turn.
- **Tests:** `scripts/reco_test.py` runs 1,120 exhaustive core combinations + 25,000 random customers against 11 rulebook invariants: 0 violations; with `--partial` (customers volunteer 1–3 extra facts mid-answer) also 0. The engine's card matches the full-information best card (or is offered as the trade-off) in 98–99% of cases. `scripts/persona_test.py`: 50/50 hand-written personas, including age, self-employed ITR and government/private cases. `scripts/conversation_test.py`: real Vijay vs an LLM customer.

## 6. Conversation design and guardrails

- **Flow:** language choice → permission → engine-driven discovery, one question at a time, skipping anything already answered → one recommendation (why it fits, one or two benefits, fee, waiver, must-say caveats) → objections → callback or application → read-back confirmation → `save_lead`.
- **Hard rules enforced in the prompt:** only the 10 non-co-branded cards; lifetime-free ≠ fee waiver ≠ first-year-free; never exceed the customer's fee limit; PIXEL restrictions for existing HDFC cardholders; INFINIA invitation-only; no premium push based on income alone; no borrowing encouragement for customers in debt; never asks for PAN, Aadhaar, OTP or CVV.
- **Lead capture** (`save_lead` tool): name, mobile, card, callback or application, preferred time, notes. Saved only after explicit consent and read-back confirmation. Written to the agent logs and `leads.jsonl` (demo only; no real application is created).
- **Bilingual:** Saaras auto-detects the spoken language. `set_language` switches Bulbul between `en-IN` and `hi-IN` (and the Piper backup voice). In Hindi mode the LLM writes brand words in Devanagari (मिलेनिया, कैशबैक) for natural pronunciation.
- **Token budget:** the prompt is kept compact (≈1.5k tokens), history is trimmed to the last 10 items, and at most 4 chunks are retrieved, so the free tier sustains a natural conversation pace.

## 7. Call handling

| Behaviour | How it works |
|---|---|
| Opening | Always English, then asks English or Hindi (`set_language` switches the voice) |
| Background | LiveKit `BackgroundAudioPlayer`: quiet office ambience, soft keyboard typing while thinking |
| Barge-in | Interruptions on (0.4 s of speech stops Vijay); coughs/"hmm" without words are false interruptions and he resumes; LiveKit BVC noise cancellation on the caller's mic |
| Silence | `user_away_timeout` = 10 s → a short check-in; counter resets when the customer speaks; after 3 unanswered check-ins, goodbye + room deleted |
| Ending | LiveKit `EndCallTool`: on "bye" / done, Vijay says goodbye, the session closes and the room is deleted, so the browser shows "Call ended" |
| No repeated questions | Each turn the LLM gets a compact list of everything the customer said, with a rule that indirect answers count |
| Contact details | `validators.py` (no AI): converts spoken digits (English, Hindi, Hinglish, "double nine"), strips +91/0, requires 10 digits starting 6-9, rejects all-same / sequential / 8+ repeated digits; name = 2-50 letters. Checked before read-back and again inside `save_lead` |

## 8. Testing done

- **Scripted text simulations** (`scripts/simulate.py`) for an English cashback shopper (→ Millennia, correct ₹1,000 fee and ₹1 lakh waiver, fee objection, callback with read-back) and a Hindi dining customer wanting lifetime-free (→ correctly refuses to call a paid card lifetime-free).
- **Retrieval test suite:** 100 cases + 40 held-out cases (`scripts/rag_test.py`), and 12 live answer checks (`scripts/answer_test.py`); see section 4.
- **Text-mode flow test** (`scripts/flow_test.py`, real tools): customer answers all discovery questions at once → Vijay recommends without re-asking; 9-digit number and `9876543210` rejected, valid number read back, lead saved once, "bye" → `end_call`.
- **Validator tests** (`uv run validators.py`): 16 phone and 8 name cases.
- **Live silent call** on the public page: check-ins at 10 s intervals (3 of them), then goodbye and automatic disconnect (~67 s).
- **End-to-end:** the public page → token → LiveKit room → cloud agent joins and greets, with the live transcript shown on the page.

## 9. Production path (what I would change)

| Area | Demo choice | Production choice |
|---|---|---|
| STT / TTS | Sarvam Saaras + Bulbul, with free backups | Same, on a provisioned Sarvam plan, extended to more Indian languages |
| LLM | Sarvam-105B on shared credits, Groq free-tier backups | A dedicated, provisioned LLM endpoint with guaranteed throughput |
| Auth | LiveKit development token server | Own token endpoint behind the bank's login / OTP |
| Leads | Logs + JSONL | CRM / LOS integration with consent capture and audit trail |
| Knowledge | Static text files | Versioned product catalogue synced from MITC and pricing pages, with source citations |
| Compliance | Prompt rules | Plus an output-policy checker, call recording consent and PII redaction |
