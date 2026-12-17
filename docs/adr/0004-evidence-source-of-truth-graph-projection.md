# ADR 0004: Evidence as Immutable Source of Truth with Graph as a Rebuildable Projection

- **Status:** Accepted
- **Date:** 2026-12-17

## Context
Process graphs extracted from interviews and operational logs evolve as prompts, LLMs, entity resolution heuristics, and employee corrections improve. If the graph itself were mutated in place without preserving underlying source evidence, improvements would destroy provenance, silently overwrite conflicts, or make hallucinations impossible to audit.

## Decision
Treat **evidence as an immutable, append-only source of truth** and treat the **context graph (`nodes`, `edges`) as a derived projection**:
1. Raw interview turn quotes, employee review confirmations/corrections, and minimized log observations are written once to an append-only `evidence` store and never edited in place.
2. Every node and edge in the graph projection must link to at least one evidence record and record the extraction model version, prompt version, confidence score, and status (`proposed`, `confirmed`, `disputed`).
3. Conflicts between interviewees or between interview claims and log observations are preserved as `disputed` items linking both sides rather than silently overwritten.
4. Dropping and rebuilding the graph projection from `evidence` (for a given extraction run/model/prompt version) must deterministically reproduce the graph.

## Alternatives Considered
1. **Mutable graph database (e.g. Neo4j) as primary store**: Splits transactions across two databases, complicates tenant RLS and auditability, and encourages in-place overwrites.
2. **Storing extracted JSON blobs per interview**: Makes cross-interview entity resolution, disputed-claim tracking, and path queries difficult.

## Consequences
- **Positive:** Full auditability, deterministic rebuilds when extraction improves, native relational transactions with PostgreSQL RLS, and simple SQL recursive CTEs for path queries.
- **Negative:** Rebuilding large graphs requires background jobs and careful idempotency; graph queries must stay indexed on PostgreSQL until scale demands a dedicated read replica or graph engine.
- **Revisit if:** Graph traversal depth/latency on millions of edges exceeds what indexed PostgreSQL recursive CTEs can serve within SLOs.
