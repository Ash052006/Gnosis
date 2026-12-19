# Gnosis ASR Recording & Annotation Guide

**Important (`AGENTS.md` Rule 10):** Never fabricate voice recordings, synthetic TTS-as-human clips, or benchmark numbers. Use this guide to record **your own real voice clips** on your MacBook and/or Windows RTX 3050 laptop.

---

## 1. Categories to Record (24 Suggested Clips)

Aim for 6 clips per category (~4–10 seconds each, natural speaking pace including realistic thinking pauses):

### A. English (`english`) — 6 clips
1. `en_01`: *"First I receive the vendor invoice by email and index it inside SAP."*
2. `en_02`: *"When the purchase order number is missing I put the bill on hold."*
3. `en_03`: *"Usually if there is a small price mismatch we check with procurement before paying."*
4. `en_04`: *"Every invoice above fifty thousand goes to the finance controller for sign off."*
5. `en_05`: *"Sometimes the goods receipt note arrives two days after the tax invoice."*
6. `en_06`: *"I run weekly payment batches every Friday after treasury verifies bank details."*

### B. Hindi (`hindi`) — 6 clips (annotated in Devanagari; transliterated in `reference_roman`)
1. `hi_01`: *"सबसे पहले मुझे ईमेल पर वेंडर का बिल मिलता है और मैं उसे सिस्टम में चढ़ाता हूँ।"*
2. `hi_02`: *"अगर बिल में परचेज़ ऑर्डर नंबर नहीं होता तो हम पेमेंट रोक देते हैं।"*
3. `hi_03`: *"अक्सर रेट में अंतर होने पर प्रोक्योरमेंट टीम से कन्फ़र्म करना पड़ता है।"*
4. `hi_04`: *"पचास हज़ार रुपये से ऊपर का बिल मैनेजर के अप्रूवल के बिना पास नहीं होता।"*
5. `hi_05`: *"कभी कभी सामान आने की पर्ची दो दिन देरी से मिलती है।"*
6. `hi_06`: *"नए वेंडर के बैंक अकाउंट बदलाव पर हम फ़ोन करके दोबारा जाँच करते हैं।"*

### C. Hinglish (`hinglish`) — 6 clips
1. `hg_01`: *"Sabse pehle email pe invoice aata hai aur hum SAP mein entry karte hain."*
2. `hg_02`: *"Agar PO missing hota hai toh hum bill hold pe rakh ke buyer ko mail karte hain."*
3. `hg_03`: *"Kabhi kabhi rate mismatch aata hai, toh procurement se confirm karna padta hai."*
4. `hg_04`: *"Fifty thousand ke upar approval ke liye finance controller ko escalate karte hain."*
5. `hg_05`: *"Duplicate invoice alert aaye toh pehle check karte hain payment batch clear hua ya nahi."*
6. `hg_06`: *"Month end pe urgent cases ke liye WhatsApp pe reminder bhej dete hain."*

### D. Business & AP Vocabulary (`ap_vocab`) — 6 clips (stress-testing domain terms & noise)
1. `vocab_01`: *"Compare the PO rate card against the GRN quantity and the tax invoice."*
2. `vocab_02`: *"Verify GST, TDS, and vendor KYC before releasing the NEFT payment batch."*
3. `vocab_03`: *"Open a clarification ticket in Jira for unknown vendor onboarding."*
4. `vocab_04`: *"Avoid split PO threshold bypass when three small invoices hit one supplier."*
5. `vocab_05`: *"Trigger a bank detail change hold and complete a callback verification."*
6. `vocab_06`: *"Auto post small variance under two percent or escalate expired contract rate."*

---

## 2. How to Record & Convert

1. Store clips under an untracked local directory such as `evals/recordings/raw/` (keep employee voice recordings out of git!).
2. Convert any `.m4a` / `.mp3` / `.wav` recording to Gnosis's standard capture format (**16 kHz, mono, 16-bit PCM WAV**):
   ```bash
   ffmpeg -y -i input.m4a -ar 16000 -ac 1 -sample_fmt s16 output.wav
   ```
3. Create a manifest file `evals/recordings/manifest.jsonl`:
   ```json
   {"id":"hg_01","category":"hinglish","language":"hinglish","audio_path":"evals/recordings/wav/hg_01.wav","reference":"Sabse pehle email pe invoice aata hai aur hum SAP mein entry karte hain.","speaker_env":"macbook-mic-quiet"}
   ```
   Optional fields: `"reference_roman"` (Romanized version when `reference` is Devanagari Hindi), `"speaker_env"` (e.g. `macbook-speaker-echo`, `rtx-headset-noisy`), `"target_terms"` (list of critical vocab terms to track recall).

---

## 3. Devanagari vs. Roman Normalization Policy

- Spoken Hindi/Hinglish Whisper outputs mix scripts depending on prompt context (`"इन्वॉइस"` vs `"invoice"`, `"पचास हज़ार"` vs `"pachaas hazar"`).
- **Strict WER/CER** compares `normalize_asr_text(reference)` vs `normalize_asr_text(hypothesis)` using:
  - Unicode NFC normalization, case-folding ASCII characters, stripping punctuation (preserving Devanagari characters `\u0900-\u097f` and combining matras `\u093e-\u0963`), and collapsing whitespace.
- **Script-Fair Hinglish Evaluation:** When a Hindi/Hinglish clip provides both `reference` (Devanagari) and `reference_roman` (Romanized), the benchmark picks the closer reference script automatically when reporting script-agnostic semantic comparison, while **strictly** reporting exact script-matched WER/CER alongside it.

---

## 4. Validate & Run the Benchmark

Validate clips first (never fails silently on sample-rate mismatch or missing audio):
```bash
cd /Users/aishwarysaxena/Desktop/Projects/Vaani
backend/.venv/bin/python -m gnosis.voice.benchmark \
  --manifest evals/recordings/manifest.jsonl \
  --validate-only
```

Run ASR comparison (one heavy model at a time on 8 GB / 16 GB machines):
```bash
backend/.venv/bin/python -m gnosis.voice.benchmark \
  --manifest evals/recordings/manifest.jsonl \
  --providers mlx_whisper:small,faster_whisper:small \
  --with-vocab-biasing \
  --hardware-label "MacBook Air M-series 16GB" \
  --output docs/benchmarks/asr-v1.md
```
