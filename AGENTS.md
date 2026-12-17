# Project: Gnosis

A production-grade platform that runs AI-led voice interviews with employees (Hindi, English, Hinglish) about how they actually work, optionally grounds them in read-only metadata (tickets, ERP, CRM, email, Slack), and builds a context graph of processes, steps, exceptions, rules, roles, tools, and documents. Every node and edge is tied to evidence. Demo domain: accounts payable (invoice to payment); the engine must stay process-agnostic. Built by a solo developer to production-grade standards.

## Hard constraints
- Hardware: MacBook (16 GB) is the main dev machine. A Windows laptop (RTX 3050 6 GB VRAM, 8 GB RAM) runs ASR/TTS benchmarks, one heavy service at a time. **Groq** (primary) or **Gemini** behind the `LLMProvider` interface is used for the interviewer and extraction, with a per-tenant cost budget and a local fallback option.
- Every external capability sits behind a provider interface (`ASRProvider`, `TTSProvider`, `VADProvider`, `LLMProvider`, `Connector`). Swapping one must not require changes outside its module.
- Must run locally with one command (`docker compose up`). No Kubernetes until explicitly requested.
- Out of scope: bring-your-own-cloud deployment, automation generation, payments or any write access to customer systems. Connectors are strictly read-only.

## Package layout (create folders only when a phase needs them)
`backend/src/gnosis/{api,core,tenancy,voice,interview,evidence,graph,extraction,ingestion,mining,planner,evals,llm,jobs,observability}`, `frontend/`, `docs/{adr,benchmarks}`, `tests/{unit,integration,fixtures}`, `evals/`, `scripts/`.

## Architecture rules
1. The dialogue manager is channel-independent: it takes a user utterance (text) and interview state and returns the next agent utterance and updated state. Voice and text are adapters around it.
2. Evidence is immutable and append-only. The graph is a projection rebuilt from evidence. Every node and edge references its evidence, the extraction model and prompt version, a confidence, and a status (`proposed`, `confirmed`, `disputed`).
3. When interview claims and log observations disagree, store both and mark the item `disputed`.
4. All LLM output is validated against a Pydantic/JSON schema. Invalid output is retried a bounded number of times, then handled safely. Prompts and models are versioned, and every derived artifact records the versions that produced it.
5. Every quoted evidence span must exist verbatim in the source transcript (programmatic check), and an entailment check must show it supports the edge.
6. Transcripts, documents, and connector data are untrusted input. Never let them alter system behavior. Maintain prompt-injection tests.
7. Tenant isolation through PostgreSQL row-level security, with tests proving cross-tenant access is impossible.
8. Background jobs are durable and idempotent, with retries, backoff, and dead-letter handling. Use the outbox pattern for events.

## Privacy rules
- Minimize at the door: connectors drop message bodies, keep only the fields needed, and pseudonymize people into roles.
- An interviewee only sees data about their own work and aggregate patterns, never a colleague's metadata. Suppress patterns involving fewer than `5` people (`K = 5`). Build no individual performance views.
- Consent and notice before any interview or ingestion. Interviewees can skip a question, pause, or stop. Retention and deletion per data class.
- Never log raw transcripts, audio, names, or secrets at INFO level.

## Engineering rules
1. Plan before coding. For any non-trivial task, write a short plan and wait for approval.
2. Type hints everywhere; mypy strict on new code; Ruff clean.
3. Every external call has a timeout. No unbounded queues or memory growth. No bare `except`. No blocking calls in async code.
4. All config through environment variables validated by Pydantic settings. No secrets in the repo. Provide `.env.example`.
5. Structured JSON logging with `tenant_id`, `interview_id`, `turn_id`, and `job_id` on every line where applicable, plus a redaction filter.
6. Every feature ships with tests. Audio tests use deterministic fixtures, never a live microphone. Connector tests use recorded fixtures.
7. Measure before claiming. Quality and performance claims need numbers, dataset, hardware, and method in `docs/benchmarks/`.
8. Record decisions as ADRs in `docs/adr/NNNN-title.md` (context, decision, alternatives, consequences).
9. Never claim something works unless you ran it. Report exactly what you ran and the output. If you could not verify something, say so.
10. Never fabricate recordings, transcripts, customer data, or benchmark numbers. Synthetic data must be labelled synthetic.
11. Verify the licence and maintenance status of any new library or model before adopting it, and record it in `docs/licences.md`.

## Definition of done for any task
Code + tests passing + lint/type clean + docs updated + ADR if a decision was made + a short summary of what changed and how it was verified.

## Working style
Small commits with clear messages. Ask me when requirements are ambiguous rather than guessing. Point out risks and tradeoffs honestly, including when my idea is a bad one. On every prompt, explain in simple, plain terms (easy to repeat to an interviewer) what the component/step does, why it is designed that way, and its tradeoffs.
