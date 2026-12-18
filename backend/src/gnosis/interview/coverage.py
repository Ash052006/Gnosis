"""Explicit, testable interview coverage state, gap detection, and dialogue policy."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

COVERAGE_TOPICS: tuple[str, ...] = (
    "role_and_scope",
    "steps",
    "inputs_and_outputs",
    "tools_and_documents",
    "decisions_and_thresholds",
    "exceptions",
    "handoffs",
    "workarounds",
    "volume_and_timing",
)

DEFAULT_TOPIC_ORDER: tuple[str, ...] = (
    "role_and_scope",
    "steps",
    "exceptions",
    "workarounds",
    "decisions_and_thresholds",
    "handoffs",
    "tools_and_documents",
    "inputs_and_outputs",
    "volume_and_timing",
)

_DEPTH_LIMITS: dict[str, int] = {
    "shallow": 1,
    "standard": 2,
    "deep": 3,
}

_VAGUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\busually\b", re.IGNORECASE),
    re.compile(r"\bit depends\b", re.IGNORECASE),
    re.compile(r"\bwhenever\b", re.IGNORECASE),
    re.compile(r"\bmost of the time\b", re.IGNORECASE),
    re.compile(r"\bsometimes\b", re.IGNORECASE),
    re.compile(r"\bgenerally\b", re.IGNORECASE),
    # Hinglish & Devanagari Hindi vague hedging cues
    re.compile(r"\bkabhi[- ]?kabhi\b", re.IGNORECASE),
    re.compile(r"\bdekhna padta\b", re.IGNORECASE),
    re.compile(r"\bdepend karta\b", re.IGNORECASE),
    re.compile(r"\balag hota\b", re.IGNORECASE),
    re.compile(r"\bzyadatar\b", re.IGNORECASE),
    re.compile(r"\baam taur\b", re.IGNORECASE),
    re.compile(r"\baksar\b", re.IGNORECASE),
    re.compile(r"\bthoda bahut\b", re.IGNORECASE),
    re.compile(r"कभी[- ]?कभी"),
    re.compile(r"देखना पड़ता"),
    re.compile(r"अलग होता"),
    re.compile(r"(?:ज़्यादातर|ज्यादातर)"),
    re.compile(r"अक्सर"),
)

_THRESHOLD_NUMBER_RE = re.compile(
    r"(?:\b\d[\d,]*(?:\.\d+)?\s*"
    r"(?:%|inr|rs|rupees|rupaye|lakh|lac|crore|hazar|hazaar|usd|\$|hours?|hrs?|ghante|days?|din|mins?|minutes?)\b"
    r"|(?:₹|\$)\s*\d[\d,]*"
    r"|\d+\s*(?:हज़ार|हजार|लाख|करोड़|रुपये|घंटे|दिन|%))",
    re.IGNORECASE,
)

_EXCEPTION_SIGNAL_RE = re.compile(
    r"(?:\b(?:missing|mismatch|duplicate|unknown|expired|invalid|error|wrong|late|delayed|"
    r"hold|reject|fail|discrepancy|fraud|split|exception|short delivery|"
    r"galti|galat|nahi mila|nahin mila|nahi aaya|nahin aaya|ruka|roka|atak|deri|bina po)\b"
    r"|गलती|गलत|नहीं मिला|नहीं आया|रुका|रोका|देरी)",
    re.IGNORECASE,
)

_HANDLER_SIGNAL_RE = re.compile(
    r"(?:\b(?:put .* on hold|hold|reject|escalate|open .* ticket|ticket|email|mail|call|"
    r"callback|chase|verify|auto-post|clear|return|request|flag|approve|onboard|block|freeze|park|"
    r"rokte|rok dete|hold pe|bhej dete|ticket raise|call karte|mail karte|email bhejte|"
    r"verify karte|puchhte|escalate karte)\b"
    r"|रोकते|रोक देते|भेज देते|टिकट|मेल करते|कॉल करते|जांच करते)",
    re.IGNORECASE,
)

_HANDOFF_SIGNAL_RE = re.compile(
    r"(?:\b(?:hand off|handoff|send to|route|escalate|forward|wait on|approve|approval|"
    r"pass to|chase|bhejte|bhej dete|forward karte|approve karte|aage bhej)\b"
    r"|भेजते|भेज देते|आगे भेज)",
    re.IGNORECASE,
)

_RECIPIENT_SIGNAL_RE = re.compile(
    r"(?:\b(?:manager|controller|procurement|treasury|clerk|buyer|site lead|finance|"
    r"cfo|vendor|team|owner|approver|sir|boss|bhaiya|head|lead|accounts)\b"
    r"|मैनेजर|अकाउंट्स|टीम)",
    re.IGNORECASE,
)

_RULE_SIGNAL_RE = re.compile(
    r"(?:\b(?:rule|policy|threshold|limit|tolerance|approval|sign-off|signoff|freeze|"
    r"above|under|over|more than|less than|callback|niyam|seema|seemaa|slab|adhikar)\b"
    r"|नियम|सीमा|मंजूरी)",
    re.IGNORECASE,
)

_STEP_SIGNAL_RE = re.compile(
    r"(?:\b(?:receive|scan|index|verify|check|lookup|match|validate|route|approve|"
    r"post|prepare|release|reconcile|onboard|chase|collect|build|execute|"
    r"aata hai|check karte|match karte|entry karte|post karte|scan karte|chadhate)\b"
    r"|चेक करते|एंट्री करते|मैच करते)",
    re.IGNORECASE,
)

_TOOL_SIGNAL_RE = re.compile(
    r"(?:\b(?:sap|erp|jira|ticket|ticketing|portal|email|outlook|whatsapp|excel|"
    r"spreadsheet|tally)\b|व्हाट्सऐप|एक्सेल|टैली)",
    re.IGNORECASE,
)

_DOC_SIGNAL_RE = re.compile(
    r"(?:\b(?:invoice|bill|po|purchase order|grn|goods receipt|kyc|challan|contract|"
    r"rate card|payment batch|bank file|tax invoice|parchi)\b|बिल|पर्ची|चिट्ठी)",
    re.IGNORECASE,
)

_WORKAROUND_SIGNAL_RE = re.compile(
    r"(?:\b(?:workaround|shortcut|informal|whatsapp|verbal|bypass|auto-post|tolerance|"
    r"month-end|unwritten|fast-track|fast track|jugaad|jugad|adjustment)\b|जुगाड़)",
    re.IGNORECASE,
)

_VOLUME_TIMING_SIGNAL_RE = re.compile(
    r"(?:\b(?:\d+\s*(?:invoices?|cases?|hours?|hrs?|ghante|days?|din|minutes?|mins?|"
    r"weekly|daily|monthly|roz|hafta|mahina)|"
    r"per day|per week|per month|sla|turnaround|cutoff|end of month|friday)\b"
    r"|रोज़|हफ्ते|महीने)",
    re.IGNORECASE,
)


class CoverageStatus(StrEnum):
    """Coverage state for each topic and discovered item."""

    UNKNOWN = "unknown"
    PARTIAL = "partial"
    COVERED = "covered"
    SKIPPED = "skipped"


class InterviewTechnique(StrEnum):
    """Explicit interviewing techniques applied by the coverage-driven interviewer."""

    TOPIC_OPEN = "topic_open"
    CONCRETE_ANCHOR = "concrete_anchor"
    MISSING_LATE_WRONG = "missing_late_wrong"
    PROBE_VAGUE = "probe_vague"
    GAP_FILL = "gap_fill"
    PARAPHRASE_CONFIRM = "paraphrase_confirm"
    SUMMARY_CLOSE = "summary_close"


class GapKind(StrEnum):
    """Types of deterministic coverage gaps."""

    VAGUE_PHRASE = "vague_phrase"
    EXCEPTION_NO_HANDLER = "exception_no_handler"
    RULE_NO_THRESHOLD = "rule_no_threshold"
    HANDOFF_NO_RECIPIENT = "handoff_no_recipient"
    STEP_NO_EXCEPTIONS = "step_no_exceptions"
    PARAPHRASE_CHECK = "paraphrase_check"
    UNCOVERED_TOPIC = "uncovered_topic"
    COMPLETE = "complete"


class DiscoveredItem(BaseModel):
    """Lightweight tracked item within a conversation for gap detection."""

    label: str
    status: CoverageStatus = CoverageStatus.PARTIAL
    has_detail: bool = False
    probed: bool = False


class QuestionGap(BaseModel):
    """Deterministic selection of the next gap and technique to ask."""

    gap_kind: GapKind
    topic: str
    technique: InterviewTechnique
    target_label: str | None = None
    rationale: str


class DialoguePolicy(BaseModel):
    """Configurable dialogue policy controlling interview length, order, and depth."""

    max_questions: int = Field(default=12, ge=3, le=30)
    topic_order: list[str] = Field(default_factory=lambda: list(DEFAULT_TOPIC_ORDER))
    probing_depth: Literal["shallow", "standard", "deep"] = "standard"
    enable_paraphrase: bool = True

    @property
    def max_probes_per_topic(self) -> int:
        return _DEPTH_LIMITS[self.probing_depth]


class CoverageState(BaseModel):
    """Structured record of what has been covered across all 9 process topics."""

    topic_status: dict[str, CoverageStatus] = Field(
        default_factory=lambda: {topic: CoverageStatus.UNKNOWN for topic in COVERAGE_TOPICS}
    )
    topic_turns: dict[str, int] = Field(
        default_factory=lambda: {topic: 0 for topic in COVERAGE_TOPICS}
    )
    steps: list[DiscoveredItem] = Field(default_factory=list)
    exceptions: list[DiscoveredItem] = Field(default_factory=list)
    handoffs: list[DiscoveredItem] = Field(default_factory=list)
    rules: list[DiscoveredItem] = Field(default_factory=list)
    unresolved_vague_phrases: list[str] = Field(default_factory=list)
    captured_facts: list[str] = Field(default_factory=list)
    facts_since_paraphrase: int = 0
    paraphrase_count: int = 0
    questions_asked: int = 0
    last_gap: QuestionGap | None = None

    def ensure_all_topics(self) -> None:
        """Backfill any newly introduced topics if deserialized from older state."""
        for topic in COVERAGE_TOPICS:
            self.topic_status.setdefault(topic, CoverageStatus.UNKNOWN)
            self.topic_turns.setdefault(topic, 0)


def _upsert_item(
    items: list[DiscoveredItem],
    label: str,
    *,
    has_detail: bool,
) -> None:
    norm = label.lower().strip()
    for item in items:
        if item.label.lower().strip() == norm:
            if has_detail:
                item.has_detail = True
                item.status = CoverageStatus.COVERED
            return
    items.append(
        DiscoveredItem(
            label=label.strip()[:120],
            status=CoverageStatus.COVERED if has_detail else CoverageStatus.PARTIAL,
            has_detail=has_detail,
        )
    )


def _mark_probed(items: list[DiscoveredItem], target_label: str | None) -> None:
    if not target_label:
        return
    norm = target_label.lower().strip()
    for item in items:
        if item.label.lower().strip() == norm:
            item.probed = True
            return


def _has_vague_phrase(text: str) -> bool:
    """Return True when the utterance contains unresolved hedging without a concrete threshold."""
    if _THRESHOLD_NUMBER_RE.search(text):
        return False
    return any(pat.search(text) is not None for pat in _VAGUE_PATTERNS)


def _has_substantive_handler(text: str) -> bool:
    """Require an explicit handling mechanism (not just vague filler) to resolve an exception."""
    return bool(_HANDLER_SIGNAL_RE.search(text)) and not _has_vague_phrase(text)


def update_coverage_from_utterance(
    state: CoverageState,
    user_text: str,
    *,
    max_probes_per_topic: int = 2,
) -> CoverageState:
    """Update CoverageState deterministically from an interviewee utterance."""
    next_cov = state.model_copy(deep=True)
    next_cov.ensure_all_topics()
    text = user_text.strip()
    if not text:
        return next_cov

    last_gap = next_cov.last_gap
    active_topic = last_gap.topic if last_gap else "role_and_scope"

    # Resolve pending probe only when the answer actually supplies the concrete detail.
    if last_gap is not None:
        next_cov.topic_turns[active_topic] = next_cov.topic_turns.get(active_topic, 0) + 1
        if last_gap.gap_kind == GapKind.VAGUE_PHRASE and next_cov.unresolved_vague_phrases:
            if not _has_vague_phrase(text) or _THRESHOLD_NUMBER_RE.search(text):
                next_cov.unresolved_vague_phrases.clear()
        elif last_gap.gap_kind == GapKind.EXCEPTION_NO_HANDLER:
            has_handler = _has_substantive_handler(text)
            for item in next_cov.exceptions:
                if item.label == last_gap.target_label:
                    item.probed = True
                    if has_handler:
                        item.has_detail = True
                        item.status = CoverageStatus.COVERED
        elif last_gap.gap_kind == GapKind.RULE_NO_THRESHOLD:
            has_thresh = bool(_THRESHOLD_NUMBER_RE.search(text))
            for item in next_cov.rules:
                if item.label == last_gap.target_label:
                    item.probed = True
                    if has_thresh:
                        item.has_detail = True
                        item.status = CoverageStatus.COVERED
        elif last_gap.gap_kind == GapKind.HANDOFF_NO_RECIPIENT:
            has_recip = bool(_RECIPIENT_SIGNAL_RE.search(text))
            for item in next_cov.handoffs:
                if item.label == last_gap.target_label:
                    item.probed = True
                    if has_recip:
                        item.has_detail = True
                        item.status = CoverageStatus.COVERED
        elif last_gap.gap_kind == GapKind.STEP_NO_EXCEPTIONS:
            for item in next_cov.steps:
                if item.label == last_gap.target_label:
                    item.probed = True
                    item.has_detail = True
                    item.status = CoverageStatus.COVERED
        elif last_gap.gap_kind == GapKind.PARAPHRASE_CHECK:
            next_cov.facts_since_paraphrase = 0

    # Detect vague language unless utterance also gave concrete numbers/steps.
    for pat in _VAGUE_PATTERNS:
        m = pat.search(text)
        if m is not None:
            phrase = m.group(0).lower()
            if (
                phrase not in next_cov.unresolved_vague_phrases
                and not _THRESHOLD_NUMBER_RE.search(text)
                and (last_gap is None or last_gap.gap_kind != GapKind.VAGUE_PHRASE)
            ):
                next_cov.unresolved_vague_phrases.append(phrase)

    # Extract concrete signals per topic.
    word_count = len(text.split())
    if active_topic == "role_and_scope" and word_count >= 5:
        next_cov.topic_status["role_and_scope"] = CoverageStatus.COVERED
        next_cov.captured_facts.append(text[:140])
        next_cov.facts_since_paraphrase += 1

    step_matches = _STEP_SIGNAL_RE.findall(text)
    if step_matches:
        has_exc_context = bool(_EXCEPTION_SIGNAL_RE.search(text))
        for verb in dict.fromkeys(s.lower() for s in step_matches[:4]):
            _upsert_item(next_cov.steps, verb, has_detail=has_exc_context)
        if next_cov.topic_status["steps"] != CoverageStatus.SKIPPED:
            next_cov.topic_status["steps"] = (
                CoverageStatus.COVERED
                if len(next_cov.steps) >= 2 and active_topic == "steps"
                else CoverageStatus.PARTIAL
            )
        next_cov.facts_since_paraphrase += 1

    exc_matches = _EXCEPTION_SIGNAL_RE.findall(text)
    if exc_matches:
        has_handler = _has_substantive_handler(text)
        for exc_kw in dict.fromkeys(e.lower() for e in exc_matches[:4]):
            _upsert_item(next_cov.exceptions, exc_kw, has_detail=has_handler)
        exc_turns = next_cov.topic_turns.get("exceptions", 0)
        ready_to_close_exc = (
            has_handler
            and active_topic == "exceptions"
            and (max_probes_per_topic <= 1 or exc_turns >= 2)
        )
        if next_cov.topic_status["exceptions"] != CoverageStatus.SKIPPED:
            next_cov.topic_status["exceptions"] = (
                CoverageStatus.COVERED if ready_to_close_exc else CoverageStatus.PARTIAL
            )
        next_cov.captured_facts.append(text[:140])
        next_cov.facts_since_paraphrase += 1

    handoff_matches = _HANDOFF_SIGNAL_RE.findall(text)
    if handoff_matches:
        has_recip = bool(_RECIPIENT_SIGNAL_RE.search(text))
        _upsert_item(next_cov.handoffs, handoff_matches[0].lower(), has_detail=has_recip)
        if next_cov.topic_status["handoffs"] != CoverageStatus.SKIPPED:
            next_cov.topic_status["handoffs"] = (
                CoverageStatus.COVERED if has_recip else CoverageStatus.PARTIAL
            )
        next_cov.facts_since_paraphrase += 1

    rule_matches = _RULE_SIGNAL_RE.findall(text)
    if rule_matches:
        has_thresh = bool(_THRESHOLD_NUMBER_RE.search(text))
        _upsert_item(next_cov.rules, rule_matches[0].lower(), has_detail=has_thresh)
        if next_cov.topic_status["decisions_and_thresholds"] != CoverageStatus.SKIPPED:
            next_cov.topic_status["decisions_and_thresholds"] = (
                CoverageStatus.COVERED if has_thresh else CoverageStatus.PARTIAL
            )
        next_cov.facts_since_paraphrase += 1

    if _TOOL_SIGNAL_RE.search(text) or _DOC_SIGNAL_RE.search(text):
        if _TOOL_SIGNAL_RE.search(text) and _DOC_SIGNAL_RE.search(text):
            next_cov.topic_status["tools_and_documents"] = CoverageStatus.COVERED
        elif next_cov.topic_status["tools_and_documents"] == CoverageStatus.UNKNOWN:
            next_cov.topic_status["tools_and_documents"] = CoverageStatus.PARTIAL
        if _DOC_SIGNAL_RE.search(text):
            next_cov.topic_status["inputs_and_outputs"] = CoverageStatus.COVERED
        next_cov.facts_since_paraphrase += 1

    if _WORKAROUND_SIGNAL_RE.search(text) and (
        next_cov.topic_status["workarounds"] != CoverageStatus.SKIPPED
    ):
        next_cov.topic_status["workarounds"] = (
            CoverageStatus.COVERED if active_topic == "workarounds" else CoverageStatus.PARTIAL
        )
        next_cov.captured_facts.append(text[:140])
        next_cov.facts_since_paraphrase += 1

    if _VOLUME_TIMING_SIGNAL_RE.search(text):
        next_cov.topic_status["volume_and_timing"] = CoverageStatus.COVERED
        next_cov.facts_since_paraphrase += 1

    # Promote active topic to covered once probing limit is reached or answer is complete.
    turns_here = next_cov.topic_turns.get(active_topic, 0)
    if next_cov.topic_status.get(active_topic) != CoverageStatus.SKIPPED:
        direct_topics = {
            "inputs_and_outputs",
            "volume_and_timing",
            "workarounds",
            "tools_and_documents",
        }
        if (turns_here >= max_probes_per_topic and word_count >= 5) or (
            active_topic in direct_topics and word_count >= 4 and turns_here >= 1
        ):
            next_cov.topic_status[active_topic] = CoverageStatus.COVERED
        elif next_cov.topic_status.get(active_topic) == CoverageStatus.UNKNOWN and word_count >= 3:
            next_cov.topic_status[active_topic] = CoverageStatus.PARTIAL

    if len(next_cov.captured_facts) > 12:
        next_cov.captured_facts = next_cov.captured_facts[-12:]

    return next_cov


def mark_topic_skipped(state: CoverageState, topic: str) -> CoverageState:
    """Mark a topic skipped and record any pending item on that topic as probed."""
    next_cov = state.model_copy(deep=True)
    next_cov.ensure_all_topics()
    if topic in next_cov.topic_status:
        next_cov.topic_status[topic] = CoverageStatus.SKIPPED
    if next_cov.last_gap is not None:
        _mark_probed(next_cov.exceptions, next_cov.last_gap.target_label)
        _mark_probed(next_cov.rules, next_cov.last_gap.target_label)
        _mark_probed(next_cov.handoffs, next_cov.last_gap.target_label)
        _mark_probed(next_cov.steps, next_cov.last_gap.target_label)
    next_cov.unresolved_vague_phrases.clear()
    return next_cov


def select_next_gap(
    state: CoverageState,
    policy: DialoguePolicy,
) -> QuestionGap:
    """Deterministically choose the highest-priority gap and interviewing technique."""
    state.ensure_all_topics()
    if state.questions_asked >= policy.max_questions:
        return QuestionGap(
            gap_kind=GapKind.COMPLETE,
            topic="closing",
            technique=InterviewTechnique.SUMMARY_CLOSE,
            rationale="Reached configured max_questions policy limit.",
        )

    # 1. Opening question if nothing asked yet
    first_topic = policy.topic_order[0] if policy.topic_order else "role_and_scope"
    if state.questions_asked == 0 and state.topic_status.get(first_topic) == CoverageStatus.UNKNOWN:
        return QuestionGap(
            gap_kind=GapKind.UNCOVERED_TOPIC,
            topic=first_topic,
            technique=InterviewTechnique.TOPIC_OPEN,
            rationale=f"Start interview by covering '{first_topic}'.",
        )

    # 2. Periodic paraphrase confirmation after accumulating >= 3 new facts
    if (
        policy.enable_paraphrase
        and state.facts_since_paraphrase >= 3
        and state.paraphrase_count < 2
        and state.questions_asked < policy.max_questions - 1
    ):
        return QuestionGap(
            gap_kind=GapKind.PARAPHRASE_CHECK,
            topic=(state.last_gap.topic if state.last_gap else "steps"),
            technique=InterviewTechnique.PARAPHRASE_CONFIRM,
            rationale="Confirm accumulated facts with a paraphrase before probing further.",
        )

    # 3. Probe unresolved vague answers ('usually', 'it depends', 'whenever')
    if state.unresolved_vague_phrases and policy.probing_depth != "shallow":
        phrase = state.unresolved_vague_phrases[0]
        topic = state.last_gap.topic if state.last_gap else "exceptions"
        if state.topic_turns.get(topic, 0) < policy.max_probes_per_topic:
            return QuestionGap(
                gap_kind=GapKind.VAGUE_PHRASE,
                topic=topic,
                technique=InterviewTechnique.PROBE_VAGUE,
                target_label=phrase,
                rationale=f"Interviewee used vague phrase '{phrase}'; probe for exact condition.",
            )

    # 4. Concrete-item gaps (exception handler, rule threshold, handoff recipient, step)
    if policy.probing_depth != "shallow":
        for item in state.exceptions:
            if (
                not item.has_detail
                and not item.probed
                and state.topic_turns.get("exceptions", 0) < policy.max_probes_per_topic
            ):
                return QuestionGap(
                    gap_kind=GapKind.EXCEPTION_NO_HANDLER,
                    topic="exceptions",
                    technique=InterviewTechnique.GAP_FILL,
                    target_label=item.label,
                    rationale=f"Exception '{item.label}' lacks a handler/resolution.",
                )

        for item in state.rules:
            if (
                not item.has_detail
                and not item.probed
                and state.topic_turns.get("decisions_and_thresholds", 0)
                < policy.max_probes_per_topic
            ):
                return QuestionGap(
                    gap_kind=GapKind.RULE_NO_THRESHOLD,
                    topic="decisions_and_thresholds",
                    technique=InterviewTechnique.GAP_FILL,
                    target_label=item.label,
                    rationale=f"Rule '{item.label}' lacks an explicit threshold or condition.",
                )

        for item in state.handoffs:
            if (
                not item.has_detail
                and not item.probed
                and state.topic_turns.get("handoffs", 0) < policy.max_probes_per_topic
            ):
                return QuestionGap(
                    gap_kind=GapKind.HANDOFF_NO_RECIPIENT,
                    topic="handoffs",
                    technique=InterviewTechnique.GAP_FILL,
                    target_label=item.label,
                    rationale=f"Handoff '{item.label}' lacks a named recipient role.",
                )

    if policy.probing_depth == "deep":
        for item in state.steps:
            if (
                not item.has_detail
                and not item.probed
                and state.topic_turns.get("exceptions", 0) < policy.max_probes_per_topic
            ):
                return QuestionGap(
                    gap_kind=GapKind.STEP_NO_EXCEPTIONS,
                    topic="exceptions",
                    technique=InterviewTechnique.MISSING_LATE_WRONG,
                    target_label=item.label,
                    rationale=f"Step '{item.label}' has no exceptions/failure cases asked yet.",
                )

    # 5. Next uncovered or partial topic in configured policy order
    for pass_status in (CoverageStatus.UNKNOWN, CoverageStatus.PARTIAL):
        for topic in policy.topic_order:
            if state.topic_status.get(topic) == pass_status:
                if state.topic_turns.get(topic, 0) >= policy.max_probes_per_topic:
                    continue
                technique = _technique_for_topic(topic, pass_status)
                return QuestionGap(
                    gap_kind=GapKind.UNCOVERED_TOPIC,
                    topic=topic,
                    technique=technique,
                    rationale=f"Topic '{topic}' is currently '{pass_status.value}'.",
                )

    return QuestionGap(
        gap_kind=GapKind.COMPLETE,
        topic="closing",
        technique=InterviewTechnique.SUMMARY_CLOSE,
        rationale="All configured topics covered or skipped.",
    )


def _technique_for_topic(topic: str, status: CoverageStatus) -> InterviewTechnique:
    if topic == "steps" and status == CoverageStatus.UNKNOWN:
        return InterviewTechnique.CONCRETE_ANCHOR
    if topic == "exceptions":
        return (
            InterviewTechnique.CONCRETE_ANCHOR
            if status == CoverageStatus.UNKNOWN
            else InterviewTechnique.MISSING_LATE_WRONG
        )
    if topic == "workarounds":
        return InterviewTechnique.MISSING_LATE_WRONG
    return InterviewTechnique.TOPIC_OPEN
