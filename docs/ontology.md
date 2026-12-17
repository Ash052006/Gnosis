# Context Graph Ontology (`ontology-v0`)

Gnosis models discovered organizational workflows as a **process-agnostic context graph** defined in [ontology.py](file:///Users/aishwarysaxena/Desktop/Projects/Vaani/backend/src/gnosis/graph/ontology.py). Every node and edge is derived from immutable evidence and carries provenance, confidence, and status.

## 1. Node Types (`NodeType`)

| Node Type | Purpose | Key Optional Fields |
| --- | --- | --- |
| `Role` | Organizational job function (pseudonymous, never real employee names) | `aliases`, `attributes` |
| `Team` | Group or department owning roles or processes | `aliases`, `attributes` |
| `Process` | End-to-end business workflow (e.g., `accounts_payable`) | `description`, `attributes` |
| `Step` | Discrete unit of work within a process | `tacit`, `attributes` |
| `Rule` | Policy, threshold, or unwritten heuristic governing a step or exception | `threshold` (`field`, `operator`, `value`, `unit`), `tacit` |
| `Exception` | Deviation, failure mode, or special case interrupting the happy path | `tacit`, `attributes` |
| `Tool` | Software system, spreadsheet, messaging channel, or portal | `aliases`, `attributes` |
| `Document` | Artifact consumed or produced (e.g., Invoice, PO, GRN) | `aliases`, `attributes` |
| `Metric` | Operational measurement (e.g., SLA hours, approval turnaround) | `attributes` |

## 2. Edge Types (`EdgeType`)

| Edge Type | Typical Direction | Semantics |
| --- | --- | --- |
| `PERFORMS` | `Role -> Step` | Role executes step |
| `PART_OF` | `Step / Exception / Role -> Process / Team` | Membership or containment |
| `NEXT` | `Step -> Step` | Control flow ordering (`condition` optional for branches) |
| `GOVERNED_BY` | `Step / Exception -> Rule` | Rule constrains or decides behavior |
| `TRIGGERS` | `Step / Rule -> Exception` | Condition or step raises exception |
| `HANDLED_BY` | `Exception -> Step / Role` | How/who resolves an exception |
| `USES` | `Step / Role -> Tool` | Tool used during step |
| `PRODUCES` | `Step -> Document` | Step creates or updates document |
| `CONSUMES` | `Step -> Document` | Step reads or requires document |
| `HANDS_OFF_TO` | `Role / Step -> Role / Step` | Inter-role or inter-step handoff |

## 3. Provenance, Confidence, and Status (Required on Every Item)

Every `GraphNode` and `GraphEdge` includes:
- `evidence_refs: list[EvidenceRef]` — source quote (`quote_text`), `interview_id`, `turn_index`, `source_type` (`interview_turn`, `employee_review`, `log_observation`).
- `confidence: float` (`0.0` to `1.0`).
- `status: "proposed" | "confirmed" | "disputed"`.
- `extraction_model` & `prompt_version` (set during extraction in Phase 5+).

## 4. Extension Points for New Domains

The core schema stays domain-neutral (no accounts-payable-specific fields on `GraphNode` or `GraphEdge`):
1. **Domain-specific metadata via `attributes`:** Store industry fields in `node.attributes` / `edge.attributes` (e.g., `{"erp_tcode": "MIRO"}` for AP, or `{"ehr_module": "triage"}` for healthcare).
2. **Vocabulary & alias normalization via `aliases`:** Map company slang (`"SAP"`, `"the ERP"`, `"our system"`) onto canonical nodes without changing node types.
3. **Rule thresholds via `RuleThreshold`:** Parameterize numeric/currency/SLA rules (`field`, `operator`, `value`, `unit`) across any domain.
4. **Future subtype extensions:** Add domain subtype tags in `attributes["subtype"]` (e.g., `"regulatory_rule"`, `"tacit_workaround"`) or subclass `GraphNode`/`GraphEdge` while keeping `NodeType` and `EdgeType` stable for cross-domain graph queries and mining.
