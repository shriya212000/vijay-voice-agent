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
        TOOLS["Tools<br/>save_lead · set_language<br/>search_knowledge_base"]
        TTS["Piper TTS (local)<br/>Hindi: rohan · English: ryan"]
    end

    subgraph Groq["Groq Cloud (open-source models)"]
        STT["Whisper large-v3-turbo<br/>speech → text"]
        LLM["gpt-oss-120b<br/>fallback: Qwen3 → gpt-oss-20b"]
    end

    UI -- "1. get ticket" --> TS
    UI <-- "2. mic audio / agent voice + live transcript" --> SFU
    SFU <--> VAD
    VAD -- "customer finished speaking" --> STT
    STT -- text --> RAG
    RAG -- "text + top facts" --> LLM
    LLM <--> TOOLS
    LLM -- "reply text (streamed)" --> TTS
    TTS -- audio --> SFU
```

## 2. One conversation turn, step by step

| # | What happens | Component | Typical time |
|---|---|---|---|
| 1 | Customer speaks; audio streams over WebRTC | LiveKit Cloud | real time |
| 2 | Detects that the customer stopped talking (handles barge-in: if the customer talks over Vijay, he stops) | Silero VAD + LiveKit turn handling | ~0.5 s of silence |
| 3 | Speech → text (English, Hindi, Hinglish) | Whisper large-v3-turbo on Groq | ~0.3 s |
| 4 | Finds the most relevant facts: top-3 semantic matches + the fact sheet of any card named + the card rules that best match the customer's needs so far | Local multilingual embeddings (fastembed / ONNX) | ~5 ms |
| 5 | Decides what to say, or calls a tool | gpt-oss-120b on Groq (auto-fallback to Qwen3, then gpt-oss-20b) | ~0.5–1 s |
| 6 | Text → speech, sentence by sentence | Piper TTS, on the agent's CPU | ~0.1 s per sentence |

## 3. Which model does what, and why

| Job | Model | Why this one |
|---|---|---|
| Speech-to-text | **Whisper large-v3-turbo** (open source), served by Groq | Strong on Indian English, Hindi and code-mixed speech; Groq runs it very fast; free tier |
| Brain (LLM) | **gpt-oss-120b** (open source), served by Groq | Follows long rulebooks well, reliable tool calling, ~0.5 s latency on Groq |
| Brain backups | **Qwen3** → **gpt-oss-20b** (open source) | Each model has its own free-tier budget (8k tokens/min). LiveKit's `FallbackAdapter` switches instantly on a rate limit or timeout |
| Knowledge retrieval | **paraphrase-multilingual-MiniLM-L12-v2** (open source, runs locally) | Understands queries in English, Hindi and Hinglish ("mujhe cashback chahiye" → Millennia); no API key; ~5 ms per search |
| Text-to-speech | **Piper** (open source, runs locally) | Free, no API, ~20× faster than real time on CPU, with Hindi and English voices |
| Voice activity / turns | **Silero VAD** (open source) | Detects speech start and stop, enabling natural turn-taking and interruptions |
| Real-time transport | **LiveKit Agents** (open source) + LiveKit Cloud | WebRTC audio, agent hosting, interruption handling, transcripts to the browser |

**Total running cost: ₹0.** Everything is either open source running inside the agent, or open-source models on free tiers.

## 4. Knowledge base and RAG design

The two source documents are converted into **131 retrieval chunks**:

| Source | Chunks | Used for |
|---|---|---|
| `kb/product_features.txt` (product features & SOC doc) | 1 per card + common charges | Fees, rewards, eligibility, charges |
| `kb/faq.txt` (FAQ doc) | 1 per Q&A (109) | Customer questions and objections |
| `kb/rules.txt` (recommendation rulebook, Section 6) | 1 per card + segments | Which card fits which customer |
| `kb/catalogue.txt` | always in the prompt | 10-card fee and waiver table, so a fee can never be guessed |

**Hybrid retrieval each turn:**
1. Semantic search on what the customer just said (top 3).
2. **Card-name boost:** if a card is mentioned (English or Devanagari spelling), its fact sheet is always included.
3. **Needs-profile match:** everything the customer has said so far is matched against the per-card rules, so the right card's rules are present at the moment of recommendation.

The retrieved chunks are injected just before the LLM answers (`on_user_turn_completed`). The prompt instructs the LLM to quote facts **only** from these chunks and to say "the bank will confirm" for anything unverified or disputed.

## 5. Conversation design and guardrails

- **Flow:** language choice → permission → 4 discovery questions, one at a time and skipping any already answered → one recommendation (why it fits, two or three benefits, fee, waiver) → objections → callback or application → read-back confirmation → `save_lead`.
- **Hard rules enforced in the prompt:** only the 10 non-co-branded cards; lifetime-free ≠ fee waiver ≠ first-year-free; never exceed the customer's fee limit; PIXEL restrictions for existing HDFC cardholders; INFINIA invitation-only; no premium push based on income alone; no borrowing encouragement for customers in debt; never asks for PAN, Aadhaar, OTP or CVV.
- **Lead capture** (`save_lead` tool): name, mobile, card, callback or application, preferred time, notes. Saved only after explicit consent and read-back confirmation. Written to the agent logs and `leads.jsonl` (demo only; no real application is created).
- **Bilingual:** `set_language` switches both the Whisper language and the Piper voice. In Hindi mode the LLM writes brand words in Devanagari (मिलेनिया, कैशबैक) so the Hindi voice pronounces them correctly.
- **Token budget:** the prompt is kept compact (≈1.5k tokens), history is trimmed to the last 10 items, and at most 4 chunks are retrieved, so the free tier sustains a natural conversation pace.

## 6. Testing done

- **Scripted text simulations** (`scripts/simulate.py`) for an English cashback shopper (→ Millennia, correct ₹1,000 fee and ₹1 lakh waiver, fee objection, callback with read-back) and a Hindi dining customer wanting lifetime-free (→ correctly refuses to call a paid card lifetime-free).
- **Retrieval checks** for English, Hindi and Hinglish queries.
- **End-to-end:** the public page → token → LiveKit room → cloud agent joins and greets, with the live transcript shown on the page.

## 7. Production path (what I would change)

| Area | Demo choice | Production choice |
|---|---|---|
| STT / TTS | Whisper + Piper (free) | **Sarvam Saaras** (STT) + **Sarvam Bulbul** (TTS) for natural Indian voices across 10+ languages |
| LLM | gpt-oss on Groq free tier | **Sarvam-M** or a dedicated, provisioned LLM endpoint with guaranteed throughput |
| Auth | LiveKit development token server | Own token endpoint behind the bank's login / OTP |
| Leads | Logs + JSONL | CRM / LOS integration with consent capture and audit trail |
| Knowledge | Static text files | Versioned product catalogue synced from MITC and pricing pages, with source citations |
| Compliance | Prompt rules | Plus an output-policy checker, call recording consent and PII redaction |
