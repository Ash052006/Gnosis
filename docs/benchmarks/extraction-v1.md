# Gnosis Extraction & Verification Benchmark (`extraction-v1`)

> **Synthetic Disclosure:** SYNTHETIC — Evaluation metrics below reflect `synthetic-ap-v1` simulated transcripts (`mode=scripted`, `prompt_version="extract-v0.1"`, `$0.00` API cost). Real interview benchmarks will be recorded separately.

---

## 1. Two-Stage Verification Performance

### Entailment Checker (`gnosis.extraction.verifier`)
Evaluated deterministically via `evaluate_entailment_checker()` across 8 labelled positive/negative edge cases (`pos_handled_by_ticket`, `pos_governed_by_threshold`, `pos_uses_tool`, `pos_handoff_recipient`, `neg_missing_target`, `neg_explicit_negation`, `neg_unrelated_no_relation`, `neg_rule_without_step`):
- **Accuracy:** `8 / 8` (`100%`)
- **False Positives:** `0`
- **False Negatives:** `0`
- **Error Rate:** `0.0000` *(tested in `tests/unit/test_phase5_extraction_and_disputes.py`)*

---

## 2. Multi-Seed Synthetic Graph Scores (`seeds=42..46`, `extractor=phase5`)

Command run:
```bash
backend/.venv/bin/python -m gnosis.evals run \
  --interviewer fixed_script,coverage_driven \
  --extractor phase5 \
  --seeds 42,43,44,45,46 \
  --mode scripted \
  --output-dir evals/reports \
  --report-name phase5_extraction_seed42_46
```

| Interviewer | Exception Recall (mean ± sd) | Min–Max | Node R | Edge R | Edge P | Hallucinated Edge Rate | Evidence Validity | Avg Questions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_script` | **0.70 ± 0.00** | 0.70–0.70 | 0.65 | 0.34 | 0.91 | 0.09 | 1.00 | 25.0 |
| `coverage_driven` | **0.92 ± 0.04** | 0.90–1.00 | 0.88 | 0.61 | 0.95 | 0.05 | 1.00 | 64.2 |

---

## 3. Most Frequent Extraction Errors & Honest Limitations

1. **Over-Eager Role Handoff Edges (`Edge Precision = 0.95`, `Hallucinated Rate = 0.05`):**
   - Because Phase 5's process-agnostic handoff detector parses `"hand off to <Role>"` directly from utterances without requiring the target edge to appear in the synthetic ground truth schema, one generic spoken mention (*"regularly wait on Procurement Officer"*) emits a real-quoted edge (`AP Clerk -[HANDS_OFF_TO]-> Procurement Officer`) that counts as an extra edge against the strict `synthetic-ap-v1` ground truth (`Evidence Validity` stays `1.00`).
2. **Offline Regex vs. Live LLM Judge Semantics:**
   - In offline/`scripted` mode (`llm=None`), extraction + entailment run with deterministic heuristics rather than `LLMProvider.structured_output`. Arbitrary phrasing in non-AP domains requires live LLM extraction (`--mode llm` with Groq/Gemini).
3. **Strict Verbatim Span Rejection:**
   - Quotes paraphrased by an LLM (missing verbatim inside the cited turn) are cleanly rejected (`rejected_verbatim_count`) rather than guessed—preventing fabricated citations, at the cost of lower recall if an LLM paraphrases Hinglish utterances.
