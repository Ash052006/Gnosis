# Gnosis Evaluation Report (`synthetic-ap-v1`, seed=42)

> **Synthetic Disclosure:** SYNTHETIC - DO NOT TREAT AS REAL CUSTOMER DATA. Simulated employees are easier than real ones.

## Run Metadata
- **Generated at:** `2026-12-17T18:07:45.898246+00:00`
- **Git commit:** `06f062c`
- **Mode:** `scripted`
- **LLM model:** `none (scripted/fallback)`
- **Prompt versions:** `{"dialogue_manager": "dialogue-v0.2", "simulated_employee": "sim-employee-v0.1", "extractor": "baseline-lexical-v0.1"}`
- **Total LLM cost:** `$0.000000`

## Synthetic Evaluation Scores

| Interviewer | Node P / R | Edge P / R | Exception Recall | Hallucinated Edge Rate | Evidence Validity | Questions | Cost (USD) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `fixed_script` | 1.00 / 0.65 | 1.00 / 0.36 | **0.70** | 0.00 | 1.00 | 25 | $0.0000 |

## Exception Breakdown
### `fixed_script`
- **Recovered (7):** Missing Purchase Order, Price Mismatch, Duplicate Invoice, Approval Above Threshold, Unknown Vendor, GRN Quantity Mismatch, Bank Detail Change Hold
- **Missed (3):** GST or Tax Mismatch, Expired Contract Rate, Split PO Threshold Bypass

## Results from Real Interviews

No real-interview benchmark runs recorded yet. Real human interviews will be reported separately from synthetic scores.

## Limits of the Synthetic Setup
- Simulated employees are easier than real employees: they stay within clean text turns, do not suffer ASR errors, and do not hesitate due to workplace trust concerns.
- The Phase 2 baseline extractor uses lexical + alias matching rather than full LLM/NLI entailment (coming in Phase 5).
