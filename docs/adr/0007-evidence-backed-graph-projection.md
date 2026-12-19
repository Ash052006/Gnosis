# ADR 0007: Evidence-Backed Context Graph Projection and Dispute Micro-Interviews

- **Status:** Accepted (Phase 5)
- **Date:** 2026-12-19

## Context

Phase 5 moves Gnosis from storing raw interview transcripts to building a queryable, tenant-isolated context graph (`graph_nodes`, `graph_edges`) while preserving strict truthfulness guarantees:
1. No node or edge may enter the graph without verbatim source evidence and entailment verification.
2. Evidence must remain immutable and append-only, and the graph must rebuild deterministically from evidence.
3. Conflicting claims (e.g., one employee quoting an approval limit of `25,000 INR` and another quoting `50,000 INR`) must never silently overwrite each other—they must be surfaced for resolution.

## Decision

1. **Dual Ledger Separation (`evidence` + `evidence_claims` vs. Derived Graph Tables):**
   - Store verified per-evidence claims cleanly in append-only `evidence_claims` tied to `extraction_runs` and immutable `evidence.id`.
   - Materialize `graph_nodes`, `graph_edges`, `node_evidence`, `edge_evidence`, `graph_status_history`, `graph_gaps`, and `micro_interviews` strictly as a derived projection via `rebuild_graph_from_evidence(...)` under full PostgreSQL RLS (`tenant_id`).
2. **Two-Stage Evidence Verification & Confidence Weighting:**
   - Stage 1 rejects any claim whose `quote_text` cannot be matched verbatim inside its cited turn (`verify_quote_verbatim`).
   - Stage 2 requires entailment verification (`check_edge_entailment`) before emitting an edge, rejecting negations and unrelated endpoints.
   - Final confidence combines extractor score, turn `asr_confidence`, and hedging penalties (`"I think"`, `"maybe"`, `"usually"`).
3. **Dispute Flagging & Automated Micro-Interview Scheduler:**
   - Conflicting rule thresholds (such as `> 25,000 INR` vs `> 50,000 INR` resolving to the same canonical `Rule`) automatically transition the node to `status = "disputed"`, preserve both evidence quotes, record a `graph_status_history` audit entry + `disputed_claim` gap, insert an anonymized `micro_interviews` record (`status = "scheduled"`), emit an idempotent `OutboxEvent` (`"graph.dispute_flagged"`), and enqueue a durable `interview.schedule_micro_interview` job.

## Alternatives Considered

- **Materializing graph rows directly in-place on each turn without `evidence_claims`:** Rejected; dropping the graph projection cleanly without re-calling hosted LLMs would be impossible or non-deterministic.
- **Last-writer-wins or highest-confidence-wins conflict resolution:** Rejected; silently hides real organizational policy mismatches (`25k` vs `50k`) that process owners need to clarify.
- **Embedding employee names inside dispute prompts:** Rejected; violates Gnosis privacy rules—micro-interview prompts describe competing thresholds anonymously.

## Consequences

- **Positive:** Graph drops/rebuilds produce identical outputs without LLM re-spend; zero orphan edges exist without verbatim evidence; conflicting limits automatically trigger privacy-safe follow-up scheduling.
- **Negative / Tradeoffs:** Requires an extra Alembic migration (`20261219_0003`) and strict maintenance of RLS policies on all 9 graph tables; rule key normalization relies on curated alias rules + numeric-suffix normalization for offline determinism.
