"""CLI evaluation runner (`python -m gnosis.evals run ...`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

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
from gnosis.interview.dialogue import DialogueManager
from gnosis.llm.base import LLMProvider
from gnosis.llm.budget import TenantBudgetGuard
from gnosis.llm.registry import create_llm_provider


class EvaluationReport(BaseModel):
    """Complete JSON-serializable evaluation report."""

    generated_at: str
    git_commit: str
    dataset_version: str
    synthetic_disclaimer: str
    seed: int
    mode: str
    model_version: str | None
    prompt_versions: dict[str, str]
    total_cost_usd: float
    scores: list[EvaluationScores]
    real_interviews_note: str = (
        "No real-interview benchmark runs recorded yet. Real human interviews "
        "will be reported separately from synthetic scores."
    )


def _git_commit_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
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
) -> DialogueManager:
    if interviewer_name == "fixed_script":
        return DialogueManager(llm=None)
    if interviewer_name == "llm_v0":
        return DialogueManager(llm=llm)
    msg = f"Unknown interviewer '{interviewer_name}'. Supported: fixed_script, llm_v0"
    raise ValueError(msg)


def render_markdown_report(report: EvaluationReport) -> str:
    """Render EvaluationReport as a concise, honest Markdown report."""
    lines: list[str] = [
        f"# Gnosis Evaluation Report (`{report.dataset_version}`, seed={report.seed})",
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
        "## Synthetic Evaluation Scores",
        "",
        "| Interviewer | Node P / R | Edge P / R | Exception Recall | "
        "Hallucinated Edge Rate | Evidence Validity | Questions | Cost (USD) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in report.scores:
        lines.append(
            f"| `{s.interviewer_name}` | {s.node_precision:.2f} / {s.node_recall:.2f} | "
            f"{s.edge_precision:.2f} / {s.edge_recall:.2f} | **{s.exception_recall:.2f}** | "
            f"{s.hallucinated_edge_rate:.2f} | {s.evidence_validity_rate:.2f} | "
            f"{s.questions_asked_total} | ${s.cost_usd:.4f} |"
        )

    lines.append("")
    lines.append("## Exception Breakdown")
    for s in report.scores:
        lines.append(f"### `{s.interviewer_name}`")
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
            "- The Phase 2 baseline extractor uses lexical + alias matching rather than full "
            "LLM/NLI entailment (coming in Phase 5).",
            "",
        ]
    )
    return "\n".join(lines)


async def run_evaluation(
    *,
    interviewers: list[str],
    seed: int = 42,
    mode: Literal["scripted", "llm"] = "scripted",
    max_turns_per_persona: int = 12,
    persona_limit: int | None = None,
    ground_truth: SyntheticCompanyGroundTruth | None = None,
) -> tuple[EvaluationReport, dict[str, list[SimulatedTranscript]]]:
    """Run simulated interviews, extract graphs, and compute scores."""
    gt = ground_truth or build_accounts_payable_ground_truth()
    personas = gt.personas[:persona_limit] if persona_limit else gt.personas

    settings = get_settings()
    budget_guard = TenantBudgetGuard(budget_usd=settings.llm_tenant_budget_usd)
    llm = create_llm_provider(settings, budget_guard=budget_guard) if mode == "llm" else None

    scores: list[EvaluationScores] = []
    transcripts_by_interviewer: dict[str, list[SimulatedTranscript]] = {}

    for interviewer_name in interviewers:
        dm = _build_dialogue_manager(interviewer_name, llm=llm)
        transcripts: list[SimulatedTranscript] = []
        for persona in personas:
            employee = SimulatedEmployee(
                persona,
                gt,
                seed=seed,
                mode=mode,
                llm=llm,
            )
            tr = await run_simulated_interview(
                dialogue_manager=dm,
                employee=employee,
                interviewer_name=interviewer_name,
                seed=seed,
                max_turns=max_turns_per_persona,
            )
            transcripts.append(tr)

        extracted = extract_baseline_graph(transcripts, vocabulary_graph=gt.graph)
        scored = score_extracted_graph(
            interviewer_name=interviewer_name,
            seed=seed,
            mode=mode,
            extracted=extracted,
            ground_truth=gt.graph,
            transcripts=transcripts,
        )
        scores.append(scored)
        transcripts_by_interviewer[interviewer_name] = transcripts

    report = EvaluationReport(
        generated_at=datetime.now(UTC).isoformat(),
        git_commit=_git_commit_short(),
        dataset_version=gt.dataset_version,
        synthetic_disclaimer=(f"{SYNTHETIC_LABEL}. Simulated employees are easier than real ones."),
        seed=seed,
        mode=mode,
        model_version=llm.model_name if llm is not None else None,
        prompt_versions={
            "dialogue_manager": DialogueManager.PROMPT_VERSION,
            "simulated_employee": SimulatedEmployee.PROMPT_VERSION,
            "extractor": EXTRACTOR_PROMPT_VERSION,
        },
        total_cost_usd=round(sum(s.cost_usd for s in scores), 6),
        scores=scores,
    )
    return report, transcripts_by_interviewer


def write_synthetic_datasets(
    output_dir: Path, *, seed: int = 42, num_cases: int = 60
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
        default="fixed_script",
        help="Comma-separated interviewers (e.g. fixed_script,llm_v0)",
    )
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--mode", choices=["scripted", "llm"], default="scripted")
    run_p.add_argument("--max-turns-per-persona", type=int, default=12)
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
    report, _ = asyncio.run(
        run_evaluation(
            interviewers=interviewers,
            seed=args.seed,
            mode=args.mode,
            max_turns_per_persona=args.max_turns_per_persona,
            persona_limit=args.persona_limit,
        )
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.report_name or f"eval_seed{args.seed}_{args.mode}"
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
