"""CLI evaluation runner (`python -m gnosis.evals run ...`) with multi-seed spread."""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import statistics
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from gnosis.core.config import get_settings
from gnosis.evals.baseline_extractor import EXTRACTOR_PROMPT_VERSION, extract_baseline_graph
from gnosis.evals.event_log import generate_synthetic_event_log
from gnosis.evals.ground_truth import (
    SYNTHETIC_LABEL,
    SyntheticCompanyGroundTruth,
    build_accounts_payable_ground_truth,
)
from gnosis.evals.scoring import EvaluationScores, score_extracted_graph
from gnosis.evals.simulator import SimulatedEmployee, SimulatedTranscript, run_simulated_interview
from gnosis.extraction.pipeline import (
    EXTRACTION_PROMPT_VERSION,
    extract_verified_claims_from_turns,
)
from gnosis.extraction.resolver import resolve_verified_claims_to_graph
from gnosis.extraction.schemas import TurnSourceRecord
from gnosis.graph.ontology import ContextGraph
from gnosis.interview.coverage import DialoguePolicy
from gnosis.interview.dialogue import DialogueManager
from gnosis.llm.base import LLMProvider
from gnosis.llm.budget import TenantBudgetGuard
from gnosis.llm.registry import create_llm_provider


class MultiSeedSummary(BaseModel):
    """Aggregated mean and spread across seeds for one interviewer."""

    interviewer_name: str
    seeds: list[int]
    exception_recall_mean: float
    exception_recall_min: float
    exception_recall_max: float
    exception_recall_stdev: float
    hallucinated_edge_rate_mean: float
    evidence_validity_mean: float
    questions_asked_mean: float
    node_recall_mean: float
    edge_recall_mean: float
    total_cost_usd: float


class EvaluationReport(BaseModel):
    """Complete JSON-serializable evaluation report."""

    generated_at: str
    git_commit: str
    dataset_version: str
    synthetic_disclaimer: str
    seed: int
    seeds: list[int] = Field(default_factory=list)
    mode: str
    model_version: str | None
    prompt_versions: dict[str, str]
    total_cost_usd: float
    scores: list[EvaluationScores]
    summaries: list[MultiSeedSummary] = Field(default_factory=list)
    real_interviews_note: str = (
        "No real-interview benchmark runs recorded yet. Real human interviews "
        "will be reported separately from synthetic scores."
    )


def _git_commit_short() -> str:
    git_bin = shutil.which("git")
    if git_bin is None:
        return "unknown"
    try:
        out = subprocess.check_output(  # noqa: S603
            [git_bin, "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _build_dialogue_manager(
    interviewer_name: str,
    *,
    llm: LLMProvider | None,
    policy: DialoguePolicy | None = None,
) -> DialogueManager:
    resolved_policy = policy or DialoguePolicy(
        max_questions=14,
        probing_depth="deep",
        enable_paraphrase=True,
    )
    if interviewer_name == "fixed_script":
        return DialogueManager(llm=None, strategy="fixed_script")
    if interviewer_name == "llm_v0":
        return DialogueManager(llm=llm, strategy="fixed_script")
    if interviewer_name == "freeform_llm":
        return DialogueManager(llm=llm, strategy="freeform", policy=resolved_policy)
    if interviewer_name == "coverage_driven":
        return DialogueManager(llm=llm, strategy="coverage", policy=resolved_policy)
    msg = (
        f"Unknown interviewer '{interviewer_name}'. "
        "Supported: fixed_script, llm_v0, freeform_llm, coverage_driven"
    )
    raise ValueError(msg)


def summarize_across_seeds(scores: list[EvaluationScores]) -> list[MultiSeedSummary]:
    """Compute mean, min, max, and stdev across seeds per interviewer."""
    by_name: dict[str, list[EvaluationScores]] = {}
    for s in scores:
        by_name.setdefault(s.interviewer_name, []).append(s)

    summaries: list[MultiSeedSummary] = []
    for name, items in by_name.items():
        exc_vals = [x.exception_recall for x in items]
        hal_vals = [x.hallucinated_edge_rate for x in items]
        ev_vals = [x.evidence_validity_rate for x in items]
        q_vals = [float(x.questions_asked_total) for x in items]
        nr_vals = [x.node_recall for x in items]
        er_vals = [x.edge_recall for x in items]
        stdev = statistics.stdev(exc_vals) if len(exc_vals) > 1 else 0.0
        summaries.append(
            MultiSeedSummary(
                interviewer_name=name,
                seeds=[x.seed for x in items],
                exception_recall_mean=round(statistics.mean(exc_vals), 4),
                exception_recall_min=round(min(exc_vals), 4),
                exception_recall_max=round(max(exc_vals), 4),
                exception_recall_stdev=round(stdev, 4),
                hallucinated_edge_rate_mean=round(statistics.mean(hal_vals), 4),
                evidence_validity_mean=round(statistics.mean(ev_vals), 4),
                questions_asked_mean=round(statistics.mean(q_vals), 2),
                node_recall_mean=round(statistics.mean(nr_vals), 4),
                edge_recall_mean=round(statistics.mean(er_vals), 4),
                total_cost_usd=round(sum(x.cost_usd for x in items), 6),
            )
        )
    return summaries


def render_markdown_report(report: EvaluationReport) -> str:
    """Render EvaluationReport as a concise, honest Markdown report."""
    seeds_str = ", ".join(str(s) for s in (report.seeds or [report.seed]))
    lines: list[str] = [
        f"# Gnosis Evaluation Report (`{report.dataset_version}`, seeds=[{seeds_str}])",
        "",
        f"> **Synthetic Disclosure:** {report.synthetic_disclaimer}",
        "",
        "## Run Metadata",
        f"- **Generated at:** `{report.generated_at}`",
        f"- **Git commit:** `{report.git_commit}`",
        f"- **Mode:** `{report.mode}`",
        f"- **LLM model:** `{report.model_version or 'none (scripted/fallback)'}`",
        f"- **Prompt versions:** `{json.dumps(report.prompt_versions)}`",
        f"- **Total LLM cost:** `${report.total_cost_usd:.6f}`",
        "",
    ]

    if report.summaries and len(report.seeds) > 1:
        lines.extend(
            [
                "## Multi-Seed Comparison Summary",
                "",
                "| Interviewer | Exception Recall (mean +/- sd) | Min-Max | Node R | Edge R | "
                "Hallucinated Rate | Evidence Validity | Avg Questions |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for m in report.summaries:
            lines.append(
                f"| `{m.interviewer_name}` | **{m.exception_recall_mean:.2f}** +/- "
                f"{m.exception_recall_stdev:.2f} | "
                f"{m.exception_recall_min:.2f}-{m.exception_recall_max:.2f} | "
                f"{m.node_recall_mean:.2f} | {m.edge_recall_mean:.2f} | "
                f"{m.hallucinated_edge_rate_mean:.2f} | {m.evidence_validity_mean:.2f} | "
                f"{m.questions_asked_mean:.1f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Per-Seed Synthetic Evaluation Scores",
            "",
            "| Interviewer | Seed | Node P / R | Edge P / R | Exception Recall | "
            "Hallucinated Edge Rate | Evidence Validity | Questions | Cost (USD) |",
            "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for s in report.scores:
        lines.append(
            f"| `{s.interviewer_name}` | {s.seed} | {s.node_precision:.2f} / "
            f"{s.node_recall:.2f} | {s.edge_precision:.2f} / {s.edge_recall:.2f} | "
            f"**{s.exception_recall:.2f}** | {s.hallucinated_edge_rate:.2f} | "
            f"{s.evidence_validity_rate:.2f} | {s.questions_asked_total} | ${s.cost_usd:.4f} |"
        )

    lines.append("")
    lines.append("## Exception Breakdown (First Seed)")
    first_seed = report.seeds[0] if report.seeds else report.seed
    for s in report.scores:
        if s.seed != first_seed:
            continue
        lines.append(f"### `{s.interviewer_name}` (seed={s.seed})")
        lines.append(
            f"- **Recovered ({len(s.matched_exceptions)}):** "
            f"{', '.join(s.matched_exceptions) or 'None'}"
        )
        lines.append(
            f"- **Missed ({len(s.missed_exceptions)}):** {', '.join(s.missed_exceptions) or 'None'}"
        )
        lines.append("")

    lines.extend(
        [
            "## Results from Real Interviews",
            "",
            report.real_interviews_note,
            "",
            "## Limits of the Synthetic Setup",
            "- Simulated employees are easier than real employees: they stay within clean text "
            "turns, do not suffer ASR errors, and do not hesitate due to workplace trust concerns.",
            "- Scripted offline mode evaluates deterministic verification & entailment "
            "heuristics; live Groq/Gemini extraction runs require `--mode llm`.",
            "",
        ]
    )
    return "\n".join(lines)


async def _run_phase5_extractor(
    transcripts: list[SimulatedTranscript],
    *,
    gt: SyntheticCompanyGroundTruth,
    llm: LLMProvider | None,
) -> ContextGraph:
    turns: list[TurnSourceRecord] = []
    for tr in transcripts:
        for t in tr.turns:
            if t.speaker != "interviewee" or not t.text.strip():
                continue
            turns.append(
                TurnSourceRecord(
                    interview_id=tr.interview_id,
                    turn_index=t.turn_index,
                    speaker_pseudonym=tr.persona_id,
                    role_label=tr.role_label,
                    text=t.text,
                    process_name=gt.process_name,
                )
            )
    batch = await extract_verified_claims_from_turns(
        turns,
        llm=llm,
        tenant_id=uuid.uuid4() if llm is not None else None,
        vocabulary_graph=gt.graph,
    )
    resolved = resolve_verified_claims_to_graph(
        process_name=gt.process_name,
        node_claims=batch.nodes,
        edge_claims=batch.edges,
    )
    return resolved.graph


async def run_evaluation(
    *,
    interviewers: list[str],
    seed: int = 42,
    seeds: list[int] | None = None,
    mode: Literal["scripted", "llm"] = "scripted",
    extractor_name: Literal["baseline", "phase5"] = "phase5",
    max_turns_per_persona: int = 16,
    persona_limit: int | None = None,
    ground_truth: SyntheticCompanyGroundTruth | None = None,
) -> tuple[EvaluationReport, dict[str, list[SimulatedTranscript]]]:
    """Run simulated interviews across one or more seeds, extract graphs, and compute scores."""
    gt = ground_truth or build_accounts_payable_ground_truth()
    personas = gt.personas[:persona_limit] if persona_limit else gt.personas
    resolved_seeds = seeds or [seed]

    settings = get_settings()
    budget_guard = TenantBudgetGuard(budget_usd=settings.llm_tenant_budget_usd)
    llm = create_llm_provider(settings, budget_guard=budget_guard) if mode == "llm" else None

    scores: list[EvaluationScores] = []
    transcripts_by_key: dict[str, list[SimulatedTranscript]] = {}

    for cur_seed in resolved_seeds:
        for interviewer_name in interviewers:
            dm = _build_dialogue_manager(interviewer_name, llm=llm)
            transcripts: list[SimulatedTranscript] = []
            for persona in personas:
                employee = SimulatedEmployee(
                    persona,
                    gt,
                    seed=cur_seed,
                    mode=mode,
                    llm=llm,
                )
                tr = await run_simulated_interview(
                    dialogue_manager=dm,
                    employee=employee,
                    interviewer_name=interviewer_name,
                    seed=cur_seed,
                    max_turns=max_turns_per_persona,
                )
                transcripts.append(tr)

            extracted = (
                extract_baseline_graph(transcripts, vocabulary_graph=gt.graph)
                if extractor_name == "baseline"
                else await _run_phase5_extractor(transcripts, gt=gt, llm=llm)
            )
            scored = score_extracted_graph(
                interviewer_name=interviewer_name,
                seed=cur_seed,
                mode=mode,
                extracted=extracted,
                ground_truth=gt.graph,
                transcripts=transcripts,
            )
            scores.append(scored)
            transcripts_by_key[f"{interviewer_name}:{cur_seed}"] = transcripts

    summaries = summarize_across_seeds(scores)
    ext_prompt = (
        EXTRACTOR_PROMPT_VERSION if extractor_name == "baseline" else EXTRACTION_PROMPT_VERSION
    )
    report = EvaluationReport(
        generated_at=datetime.now(UTC).isoformat(),
        git_commit=_git_commit_short(),
        dataset_version=gt.dataset_version,
        synthetic_disclaimer=(f"{SYNTHETIC_LABEL}. Simulated employees are easier than real ones."),
        seed=resolved_seeds[0],
        seeds=resolved_seeds,
        mode=mode,
        model_version=llm.model_name if llm is not None else None,
        prompt_versions={
            "dialogue_manager": DialogueManager.PROMPT_VERSION,
            "simulated_employee": SimulatedEmployee.PROMPT_VERSION,
            "extractor": ext_prompt,
        },
        total_cost_usd=round(sum(s.cost_usd for s in scores), 6),
        scores=scores,
        summaries=summaries,
    )
    return report, transcripts_by_key


def write_synthetic_datasets(
    output_dir: Path,
    *,
    seed: int = 42,
    num_cases: int = 60,
) -> tuple[Path, Path]:
    """Write versioned synthetic AP ground truth and event log JSON files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    gt = build_accounts_payable_ground_truth()
    events = generate_synthetic_event_log(gt, num_cases=num_cases, seed=seed)

    gt_path = output_dir / "synthetic_ap_v1.json"
    ev_path = output_dir / "synthetic_ap_events_v1.json"
    gt_path.write_text(gt.model_dump_json(indent=2) + "\n", encoding="utf-8")
    ev_path.write_text(events.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return gt_path, ev_path


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m gnosis.evals`."""
    parser = argparse.ArgumentParser(prog="python -m gnosis.evals")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run evaluation against the synthetic company")
    run_p.add_argument(
        "--interviewer",
        default="fixed_script,freeform_llm,coverage_driven",
        help="Comma-separated interviewers",
    )
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument(
        "--seeds",
        default=None,
        help="Optional comma-separated seeds (e.g. 42,43,44,45,46)",
    )
    run_p.add_argument("--mode", choices=["scripted", "llm"], default="scripted")
    run_p.add_argument("--extractor", choices=["baseline", "phase5"], default="phase5")
    run_p.add_argument("--max-turns-per-persona", type=int, default=16)
    run_p.add_argument("--persona-limit", type=int, default=None)
    run_p.add_argument("--output-dir", default="evals/reports")
    run_p.add_argument("--report-name", default=None)
    run_p.add_argument("--fail-under-exception-recall", type=float, default=None)
    run_p.add_argument("--fail-under-evidence-validity", type=float, default=None)

    gen_p = sub.add_parser("generate-datasets", help="Write synthetic dataset JSON files")
    gen_p.add_argument("--output-dir", default="evals/datasets")
    gen_p.add_argument("--seed", type=int, default=42)
    gen_p.add_argument("--num-cases", type=int, default=60)

    args = parser.parse_args(argv)

    if args.command == "generate-datasets":
        gt_path, ev_path = write_synthetic_datasets(
            Path(args.output_dir), seed=args.seed, num_cases=args.num_cases
        )
        print(f"Wrote {gt_path} and {ev_path}")
        return 0

    interviewers = [x.strip() for x in str(args.interviewer).split(",") if x.strip()]
    parsed_seeds = (
        [int(s.strip()) for s in str(args.seeds).split(",") if s.strip()]
        if args.seeds
        else [args.seed]
    )
    report, _ = asyncio.run(
        run_evaluation(
            interviewers=interviewers,
            seed=parsed_seeds[0],
            seeds=parsed_seeds,
            mode=args.mode,
            extractor_name=args.extractor,
            max_turns_per_persona=args.max_turns_per_persona,
            persona_limit=args.persona_limit,
        )
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.report_name or f"eval_seed{parsed_seeds[0]}_{args.mode}"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md_text = render_markdown_report(report)
    md_path.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Saved JSON report: {json_path}")
    print(f"Saved Markdown report: {md_path}")

    for s in report.scores:
        if (
            args.fail_under_exception_recall is not None
            and s.exception_recall < args.fail_under_exception_recall
        ):
            print(
                f"FAIL: {s.interviewer_name} exception_recall {s.exception_recall} "
                f"< {args.fail_under_exception_recall}",
                file=sys.stderr,
            )
            return 2
        if (
            args.fail_under_evidence_validity is not None
            and s.evidence_validity_rate < args.fail_under_evidence_validity
        ):
            print(
                f"FAIL: {s.interviewer_name} evidence_validity_rate {s.evidence_validity_rate} "
                f"< {args.fail_under_evidence_validity}",
                file=sys.stderr,
            )
            return 2

    return 0
