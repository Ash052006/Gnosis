# Gnosis Evaluation Report (`synthetic-ap-v1`, seeds=[42, 43, 44, 45, 46])

> **Synthetic Disclosure:** SYNTHETIC - DO NOT TREAT AS REAL CUSTOMER DATA. Simulated employees are easier than real ones.

## Run Metadata
- **Generated at:** `2026-12-18T07:43:57.829545+00:00`
- **Git commit:** `c083820`
- **Mode:** `scripted`
- **LLM model:** `none (scripted/fallback)`
- **Prompt versions:** `{"dialogue_manager": "coverage-v0.3", "simulated_employee": "sim-employee-v0.1", "extractor": "baseline-lexical-v0.1"}`
- **Total LLM cost:** `$0.000000`

## Multi-Seed Comparison Summary

| Interviewer | Exception Recall (mean +/- sd) | Min-Max | Node R | Edge R | Hallucinated Rate | Evidence Validity | Avg Questions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_script` | **0.70** +/- 0.00 | 0.70-0.70 | 0.65 | 0.35 | 0.00 | 1.00 | 25.0 |
| `freeform_llm` | **0.70** +/- 0.00 | 0.70-0.70 | 0.65 | 0.35 | 0.00 | 1.00 | 70.0 |
| `coverage_driven` | **0.92** +/- 0.04 | 0.90-1.00 | 0.88 | 0.61 | 0.00 | 1.00 | 64.2 |

## Per-Seed Synthetic Evaluation Scores

| Interviewer | Seed | Node P / R | Edge P / R | Exception Recall | Hallucinated Edge Rate | Evidence Validity | Questions | Cost (USD) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `fixed_script` | 42 | 1.00 / 0.65 | 1.00 / 0.36 | **0.70** | 0.00 | 1.00 | 25 | $0.0000 |
| `freeform_llm` | 42 | 1.00 / 0.65 | 1.00 / 0.36 | **0.70** | 0.00 | 1.00 | 70 | $0.0000 |
| `coverage_driven` | 42 | 1.00 / 0.89 | 1.00 / 0.63 | **1.00** | 0.00 | 1.00 | 62 | $0.0000 |
| `fixed_script` | 43 | 1.00 / 0.65 | 1.00 / 0.36 | **0.70** | 0.00 | 1.00 | 25 | $0.0000 |
| `freeform_llm` | 43 | 1.00 / 0.65 | 1.00 / 0.36 | **0.70** | 0.00 | 1.00 | 70 | $0.0000 |
| `coverage_driven` | 43 | 1.00 / 0.88 | 1.00 / 0.60 | **0.90** | 0.00 | 1.00 | 66 | $0.0000 |
| `fixed_script` | 44 | 1.00 / 0.65 | 1.00 / 0.33 | **0.70** | 0.00 | 1.00 | 25 | $0.0000 |
| `freeform_llm` | 44 | 1.00 / 0.65 | 1.00 / 0.33 | **0.70** | 0.00 | 1.00 | 70 | $0.0000 |
| `coverage_driven` | 44 | 1.00 / 0.88 | 1.00 / 0.60 | **0.90** | 0.00 | 1.00 | 64 | $0.0000 |
| `fixed_script` | 45 | 1.00 / 0.65 | 1.00 / 0.36 | **0.70** | 0.00 | 1.00 | 25 | $0.0000 |
| `freeform_llm` | 45 | 1.00 / 0.65 | 1.00 / 0.36 | **0.70** | 0.00 | 1.00 | 70 | $0.0000 |
| `coverage_driven` | 45 | 1.00 / 0.88 | 1.00 / 0.60 | **0.90** | 0.00 | 1.00 | 65 | $0.0000 |
| `fixed_script` | 46 | 1.00 / 0.65 | 1.00 / 0.33 | **0.70** | 0.00 | 1.00 | 25 | $0.0000 |
| `freeform_llm` | 46 | 1.00 / 0.65 | 1.00 / 0.33 | **0.70** | 0.00 | 1.00 | 70 | $0.0000 |
| `coverage_driven` | 46 | 1.00 / 0.88 | 1.00 / 0.62 | **0.90** | 0.00 | 1.00 | 64 | $0.0000 |

## Exception Breakdown (First Seed)
### `fixed_script` (seed=42)
- **Recovered (7):** Missing Purchase Order, Price Mismatch, Duplicate Invoice, Approval Above Threshold, Unknown Vendor, GRN Quantity Mismatch, Bank Detail Change Hold
- **Missed (3):** GST or Tax Mismatch, Expired Contract Rate, Split PO Threshold Bypass

### `freeform_llm` (seed=42)
- **Recovered (7):** Missing Purchase Order, Price Mismatch, Duplicate Invoice, Approval Above Threshold, Unknown Vendor, GRN Quantity Mismatch, Bank Detail Change Hold
- **Missed (3):** GST or Tax Mismatch, Expired Contract Rate, Split PO Threshold Bypass

### `coverage_driven` (seed=42)
- **Recovered (10):** Missing Purchase Order, Price Mismatch, Duplicate Invoice, Approval Above Threshold, Unknown Vendor, GRN Quantity Mismatch, GST or Tax Mismatch, Bank Detail Change Hold, Expired Contract Rate, Split PO Threshold Bypass
- **Missed (0):** None

## Results from Real Interviews

No real-interview benchmark runs recorded yet. Real human interviews will be reported separately from synthetic scores.

## Limits of the Synthetic Setup
- Simulated employees are easier than real employees: they stay within clean text turns, do not suffer ASR errors, and do not hesitate due to workplace trust concerns.
- The Phase 2 baseline extractor uses lexical + alias matching rather than full LLM/NLI entailment (coming in Phase 5).
