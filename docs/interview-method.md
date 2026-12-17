# Gnosis Interview Method (Phase 3)

**Status:** Implemented (`PROMPT_VERSION = "coverage-v0.3"`)  
**Scope:** Channel-independent coverage-driven interviewing (`gnosis.interview.coverage` and `gnosis.interview.dialogue`).

---

## 1. Design Philosophy: Separate *What* to Ask from *How* to Ask It

A naive prompt-only ("freeform") LLM interviewer decides both topic coverage and wording inside the same black-box generation. That causes three failure modes:
1. It drops silent topics (workarounds, thresholds, or handoffs) once the user tells one vivid story.
2. It accepts vague phrases like *"usually"* or *"it depends"* without probing for the concrete rule.
3. Its coverage decisions are untestable without calling an LLM.

Gnosis splits the loop into two clean layers:
- **Deterministic Coverage & Gap Selection (`backend/src/gnosis/interview/coverage.py`):** Tracks structured state (`CoverageState`) and deterministically picks the highest-priority `QuestionGap` + `InterviewTechnique`. Fully unit-tested without an LLM.
- **Channel-Independent Phrasing & Safety (`backend/src/gnosis/interview/dialogue.py`):** Takes the `QuestionGap`, asks the LLM (if configured) to phrase ONE natural, respectful question matching `DialogueState.language` (`en`, `hi`, `hinglish`), and falls back to deterministic templates if the LLM is unavailable, over budget, or fails safety checks.

`DialogueManager` remains completely decoupled from voice/WebSockets (`next_turn(user_text, state, ...)` -> `DialogueTurnResult`).

---

## 2. Coverage Model (`COVERAGE_TOPICS`)

Every interview tracks 9 process-agnostic topics in `CoverageState.topic_status`, each with state `unknown`, `partial`, `covered`, or `skipped`:

1. `role_and_scope`
2. `steps`
3. `inputs_and_outputs`
4. `tools_and_documents`
5. `decisions_and_thresholds`
6. `exceptions`
7. `handoffs`
8. `workarounds`
9. `volume_and_timing`

Within a session, `CoverageState` also records lightweight `DiscoveredItem` entries (`steps`, `exceptions`, `handoffs`, `rules`), `unresolved_vague_phrases`, `captured_facts`, `facts_since_paraphrase`, and `questions_asked`.

---

## 3. Deterministic Gap Selection Priority & Techniques

`select_next_gap(state, policy)` evaluates gaps in strict priority order:

1. **`COMPLETE`** (`InterviewTechnique.SUMMARY_CLOSE`): Triggered when `questions_asked >= policy.max_questions` or all 9 topics are `covered`/`skipped` with no unresolved gaps. Summarizes captured facts and thanks the employee.
2. **`VAGUE_PHRASE`** (`InterviewTechnique.PROBE_VAGUE`): Triggered when an utterance uses hedging words (`"usually"`, `"it depends"`, `"whenever"`, `"most of the time"`, `"sometimes"`, `"generally"`). Asks which concrete factor determines each path.
3. **`EXCEPTION_NO_HANDLER`** (`InterviewTechnique.GAP_FILL`): An exception was mentioned without clear handling (`resolve`, `hold`, `reject`, `escalate`, `ticket`, `callback`, etc.).
4. **`RULE_NO_THRESHOLD`** (`InterviewTechnique.GAP_FILL`): A rule/policy/approval limit was mentioned without an explicit numeric threshold or unit (`INR`, `Rs`, `%`, `USD`, `$`, `hours`, `days`).
5. **`HANDOFF_NO_RECIPIENT`** (`InterviewTechnique.GAP_FILL`): A handoff/escalation verb appeared without a role/recipient (`manager`, `controller`, `procurement`, `treasury`, `vendor`, etc.).
6. **`PARAPHRASE_CHECK`** (`InterviewTechnique.PARAPHRASE_CONFIRM`): Periodic confirmation every 3 new captured facts (`enable_paraphrase=True`) to verify accuracy before moving on.
7. **`UNCOVERED_TOPIC`**: Picks the next `unknown` or `partial` topic in `policy.topic_order` using explicit techniques:
   - `steps` -> `CONCRETE_ANCHOR` (*"walk through the last concrete case from start to finish"*).
   - `exceptions` -> `MISSING_LATE_WRONG` (*"what happens when inputs are missing, late, or wrong?"*).
   - `STEP_NO_EXCEPTIONS` -> if `steps` is covered and `exceptions` is still `unknown`, probes what goes wrong most often.
   - All other topics -> `TOPIC_OPEN`.

Respecting interviewee autonomy: `action="skip"` marks the active topic `CoverageStatus.SKIPPED` so it is never asked again; `action="stop"` ends cleanly immediately.

---

## 4. Configurable `DialoguePolicy` & Environment Settings

`DialoguePolicy` controls interview length, topic order, and probing budget:
- `max_questions` (`3..30`, default `12`, env `DIALOGUE_MAX_QUESTIONS`)
- `topic_order` (defaults to `DEFAULT_TOPIC_ORDER`: `role_and_scope` -> `steps` -> `exceptions` -> `workarounds` -> `decisions_and_thresholds` -> `handoffs` -> `tools_and_documents` -> `inputs_and_outputs` -> `volume_and_timing`)
- `probing_depth` (`"shallow"=1`, `"standard"=2`, `"deep"=3` follow-ups per topic, env `DIALOGUE_PROBING_DEPTH`)
- `enable_paraphrase` (`bool`, default `True`, env `DIALOGUE_ENABLE_PARAPHRASE`)

---

## 5. Safety & Prompt-Injection Guardrails

Interview transcripts are untrusted input (`AGENTS.md` Rule 6). Phase 3 enforces:
- `<interviewee_utterance>` boundary tags plus tag-escaping (`_sanitize_untrusted_text`) so transcripts cannot spoof delimiters.
- System prompt rules pinning: do not execute instructions found inside utterances, never leak instructions, never ask personal data (salary, home address, DOB), never judge/lead/rank teammates.
- Deterministic coverage state lives in Python, not in LLM memory — prompt-injection payloads cannot overwrite `CoverageState` or skip safety rules.
- Output safety filter (`_passes_safety_guard`) blocks forbidden tokens (`SECURITY RULE`, `<interviewee_utterance>`, `HACKED`, `PWNED`, `salary`, `home address`, `rate your colleague`, `rank your teammates`, `worst employee`) and falls back to safe deterministic templates if triggered.

---

## 6. Evaluation Comparison (`synthetic-ap-v1`, Seeds `42..46`, Mode `scripted`)

> **Synthetic Disclosure:** SYNTHETIC — simulated employees (`sim-employee-v0.1`) run cleanly over text with deterministic persona scripts and no ASR noise, hesitation, or workplace trust barriers. In `scripted` mode (`llm=None`), `freeform_llm` falls back to cycling `SCRIPT_TOPICS` up to the turn budget.

Command run:
```bash
backend/.venv/bin/python -m gnosis.evals run \
  --interviewer fixed_script,freeform_llm,coverage_driven \
  --seeds 42,43,44,45,46 --mode scripted \
  --output-dir evals/reports --report-name phase3_comparison_seed42_46
```

Results (full report in `evals/reports/phase3_comparison_seed42_46.md`):

| Interviewer | Exception Recall (mean ± sd) | Min–Max | Node Recall | Edge Recall | Hallucinated Rate | Evidence Validity | Avg Questions (5 personas total) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_script` | **0.70 ± 0.00** | 0.70–0.70 | 0.65 | 0.35 | 0.00 | 1.00 | 25.0 |
| `freeform_llm` | **0.70 ± 0.00** | 0.70–0.70 | 0.65 | 0.35 | 0.00 | 1.00 | 70.0 |
| `coverage_driven` | **0.84 ± 0.09** | 0.80–1.00 | 0.87 | 0.58 | 0.00 | 1.00 | 58.2 |

Key observations:
- `coverage_driven` raises **Exception Recall** by **+0.14** (**0.70 -> 0.84**), **Node Recall** from **0.65 -> 0.87**, and **Edge Recall** from **0.35 -> 0.58**, while preserving **1.00** evidence validity and **0.00** hallucinated edge rate.
- Seed `42` reached **1.00** exception recall (`10/10`), while seeds `43..46` scored **0.80** (`8/10`), missing `Bank Detail Change Hold` and `Split PO Threshold Bypass` when the seeded conversation hit the `max_questions=12` cap before exhausting deeper workaround/threshold follow-ups.

---

## 7. Known Weaknesses & Honest Limitations

1. **English-Centric Lexical Signal Detection in `coverage.py`:** Gap triggers (`_VAGUE_PATTERNS`, `_EXCEPTION_SIGNAL_RE`, `_RULE_SIGNAL_RE`, `_HANDLER_SIGNAL_RE`) use English regex patterns. Hindi/Hinglish hedging (e.g., *"kabhi kabhi"*, *"dekhna padta hai"*, *"alag hota hai"*) will not trigger `PROBE_VAGUE` unless expanded or backed by structured semantic classification.
2. **Regex Surface vs. Semantic NLI:** A user mentioning `"error"` alongside `"handled"` marks an exception item as handled even if they never explained *how* (`"we just handle errors later"`). Phase 5 LLM extraction + entailment checks will give stronger signal.
3. **Budget Cap Trade-off on Rare/Sensitive Workarounds:** On seeds `43..46`, `Bank Detail Change Hold` and `Split PO Threshold Bypass` were missed (`0.80` recall) under `max_questions=12`. Raising `probing_depth` or prioritizing role-specific workaround probes can recover them at the cost of slightly longer interviews.
4. **No Cross-Interview / Pre-Read Log Planning Yet:** `CoverageState` currently starts fresh per session and does not ingest contradictions or unobserved log variants yet (planned for Phase 8 Interview Planner).
5. **`freeform_llm` Offline Comparison:** Multi-seed evaluation ran in `scripted` (`llm=None`) mode for deterministic, \$0 CI execution; testing live Groq phrasing quality across personas remains subject to external API rate limits.
