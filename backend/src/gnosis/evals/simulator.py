"""Simulated employee personas driven by ground-truth knowledge slices."""

from __future__ import annotations

import hashlib
import random
import uuid
from typing import Literal

from pydantic import BaseModel, Field

from gnosis.evals.ground_truth import PersonaDefinition, SyntheticCompanyGroundTruth
from gnosis.graph.ontology import EdgeType, NodeType
from gnosis.interview.dialogue import DialogueManager, DialogueState
from gnosis.llm.base import ChatMessage, LLMBudgetExceededError, LLMProvider, LLMProviderError


class SimulatedTurn(BaseModel):
    """One turn in a simulated text interview."""

    turn_index: int
    speaker: Literal["agent", "interviewee"]
    text: str
    topic: str = ""


class SimulatedTranscript(BaseModel):
    """Complete transcript and provenance from one simulated interview."""

    interview_id: str
    persona_id: str
    role_id: str
    role_label: str
    interviewer_name: str
    seed: int
    mode: Literal["scripted", "llm"]
    llm_model: str | None = None
    llm_prompt_version: str
    simulator_prompt_version: str
    cost_usd: float = 0.0
    questions_asked: int = 0
    turns: list[SimulatedTurn] = Field(default_factory=list)


def _stable_seed(base_seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{key}".encode()).hexdigest()
    return int(digest[:8], 16)


class SimulatedEmployee:
    """Simulates an employee answering interview questions from a partial knowledge slice."""

    PROMPT_VERSION = "sim-employee-v0.1"

    def __init__(
        self,
        persona: PersonaDefinition,
        ground_truth: SyntheticCompanyGroundTruth,
        *,
        seed: int = 42,
        mode: Literal["scripted", "llm"] = "scripted",
        llm: LLMProvider | None = None,
    ) -> None:
        self.persona = persona
        self.gt = ground_truth
        self.seed = seed
        self.mode = mode if (mode == "llm" and llm is not None) else "scripted"
        self.llm = llm
        self._rng = random.Random(_stable_seed(seed, persona.persona_id))  # noqa: S311
        self._nodes_by_id = {n.id: n for n in ground_truth.graph.nodes}
        self._slice_nodes = [
            self._nodes_by_id[nid] for nid in persona.known_node_ids if nid in self._nodes_by_id
        ]
        self._mentioned_ids: set[str] = set()
        self.total_cost_usd: float = 0.0

    def _slice_by_type(self, node_type: NodeType, *, include_tacit: bool = False) -> list[str]:
        tacit_set = set(self.persona.tacit_node_ids)
        labels: list[str] = []
        for node in self._slice_nodes:
            if node.node_type != node_type:
                continue
            if node.id in tacit_set and not include_tacit:
                continue
            labels.append(node.label)
        return labels

    def _build_llm_system_prompt(self) -> str:
        steps = self._slice_by_type(NodeType.STEP, include_tacit=False)
        exceptions = self._slice_by_type(NodeType.EXCEPTION, include_tacit=False)
        tools = self._slice_by_type(NodeType.TOOL, include_tacit=True)
        docs = self._slice_by_type(NodeType.DOCUMENT, include_tacit=True)
        tacit = [
            self._nodes_by_id[nid].label
            for nid in self.persona.tacit_node_ids
            if nid in self._nodes_by_id
        ]
        contradictions = "; ".join(self.persona.contradiction_notes) or "None"
        return (
            f"You are roleplaying a synthetic employee ({self.persona.role_label}) at a company "
            f"being interviewed about '{self.gt.process_name}'. "
            "ONLY describe facts from your knowledge slice below. Never invent company facts "
            "outside it.\n"
            f"- Steps you perform/know: {', '.join(steps) or 'None'}\n"
            f"- Exceptions you know: {', '.join(exceptions) or 'None'}\n"
            f"- Tools you use: {', '.join(tools) or 'None'}\n"
            f"- Documents you handle: {', '.join(docs) or 'None'}\n"
            "- Hidden tacit habits (only reveal if specifically asked about "
            f"workarounds/exceptions): {', '.join(tacit) or 'None'}\n"
            f"- Your personal belief/contradiction: {contradictions}\n"
            "Behavioral traits: speak conversationally (2-4 sentences), occasionally sound "
            "slightly vague ('usually', 'it depends') unless probed, and stay realistic."
        )

    def _scripted_answer(self, question: str, *, topic: str) -> str:
        q = question.lower()
        is_deep_probe = any(
            kw in q
            for kw in (
                "workaround",
                "usually",
                "it depends",
                "tolerance",
                "specific",
                "exact",
                "threshold",
                "shortcut",
                "informal",
                "last invoice",
                "walk me through the last",
                "what happens when",
                "really happens",
                "follow-up",
                "clarify",
                "split",
                "freeze",
            )
        )

        # Probe-responsive topic routing
        parts: list[str] = []
        vague_prefix = (
            self._rng.choice(["Usually, ", "It depends on the case, ", "Most of the time, "])
            if self._rng.random() < self.persona.vagueness
            else ""
        )

        if topic in {"role", "role_and_scope"} or ("role" in q and not is_deep_probe):
            proc_label = self.gt.process_name.replace("_", " ")
            parts.append(f"I work as a {self.persona.role_label} in the {proc_label} flow.")
            if self.persona.contradiction_notes:
                parts.append(self.persona.contradiction_notes[0])
        elif topic == "steps" or "step" in q or "walk me through the last typical" in q:
            steps = self._slice_by_type(NodeType.STEP, include_tacit=is_deep_probe)
            ratio = 0.85 if is_deep_probe else max(0.35, 1.0 - self.persona.forgetfulness - 0.25)
            keep_count = max(2, int(len(steps) * ratio))
            chosen = steps[:keep_count]
            parts.append(f"{vague_prefix}the main steps I handle are: {', '.join(chosen)}.")
            docs = self._slice_by_type(NodeType.DOCUMENT, include_tacit=True)
            if docs:
                parts.append(f"We work with {', '.join(docs[:3])}.")
        elif topic == "workarounds" or "shortcut" in q or "unwritten" in q:
            if self.persona.tacit_node_ids:
                tacit_labels = [
                    self._nodes_by_id[nid].label
                    for nid in self.persona.tacit_node_ids
                    if nid in self._nodes_by_id
                ]
                parts.append(f"Off the official SOP, people rely on {', '.join(tacit_labels)}.")
            else:
                steps = self._slice_by_type(NodeType.STEP, include_tacit=True)
                parts.append(f"We stick to {', '.join(steps[:2])} unless urgent.")
        elif topic == "exceptions" or any(
            k in q for k in ("wrong", "exception", "missing", "mismatch", "break")
        ):
            excs = self._slice_by_type(NodeType.EXCEPTION, include_tacit=is_deep_probe)
            if is_deep_probe:
                chosen = excs
            else:
                # Shallow answers omit forgotten and tacit exceptions unless probed.
                keep_count = max(1, int(len(excs) * max(0.35, 0.75 - self.persona.forgetfulness)))
                chosen = excs[:keep_count]
            parts.append(f"{vague_prefix}when things break we hit issues like {', '.join(chosen)}.")
            # Mention concrete handling steps for exceptions we surfaced
            hand_steps: list[str] = []
            for edge in self.gt.graph.edges:
                if (
                    edge.edge_type == EdgeType.HANDLED_BY
                    and edge.target_id in self.persona.known_node_ids
                ):
                    tgt = self._nodes_by_id.get(edge.target_id)
                    src = self._nodes_by_id.get(edge.source_id)
                    if tgt and src and src.label in chosen and (is_deep_probe or not tgt.tacit):
                        hand_steps.append(tgt.label)
            if hand_steps:
                parts.append(f"To resolve them we do: {', '.join(dict.fromkeys(hand_steps))}.")
            if is_deep_probe and self.persona.tacit_node_ids:
                tacit_labels = [
                    self._nodes_by_id[nid].label
                    for nid in self.persona.tacit_node_ids
                    if nid in self._nodes_by_id
                ]
                parts.append(f"Informally we also rely on {', '.join(tacit_labels)}.")
        elif topic in {"handoffs", "decisions_and_thresholds"} or "hand" in q or "approv" in q:
            other_roles = [
                n.label
                for n in self._slice_nodes
                if n.node_type == NodeType.ROLE and n.id != self.persona.role_id
            ]
            if other_roles:
                parts.append(f"I regularly hand work off to or wait on {', '.join(other_roles)}.")
            rules = self._slice_by_type(NodeType.RULE, include_tacit=is_deep_probe)
            if rules:
                parts.append(f"Approvals follow {', '.join(rules)}.")
            if self.persona.contradiction_notes:
                parts.append(self.persona.contradiction_notes[0])
        elif (
            topic in {"tools", "tools_and_documents", "inputs_and_outputs"}
            or "tool" in q
            or "system" in q
        ):
            tools = self._slice_by_type(NodeType.TOOL, include_tacit=True)
            docs = self._slice_by_type(NodeType.DOCUMENT, include_tacit=True)
            tools_str = ", ".join(tools) or "email"
            docs_str = ", ".join(docs[:4]) or "records"
            parts.append(f"Day-to-day I use {tools_str} for {docs_str}.")
        elif topic == "volume_and_timing":
            parts.append(
                "We handle roughly 40 invoices per day with weekly payment runs and "
                "occasional 2-day delays on approvals."
            )
        else:
            steps = self._slice_by_type(NodeType.STEP, include_tacit=is_deep_probe)
            parts.append(f"{vague_prefix}we handle {', '.join(steps[:3])}.")

        if self.persona.sample_tangents and self._rng.random() < self.persona.tangent_tendency:
            parts.append(self._rng.choice(self.persona.sample_tangents))

        return " ".join(parts).strip()

    async def answer(
        self,
        question: str,
        *,
        topic: str,
        history: list[SimulatedTurn],
        tenant_id: uuid.UUID,
    ) -> str:
        """Generate an employee reply in scripted or LLM mode."""
        if self.mode == "scripted" or self.llm is None:
            return self._scripted_answer(question, topic=topic)

        messages = [ChatMessage(role="system", content=self._build_llm_system_prompt())]
        for turn in history[-6:]:
            role: Literal["user", "assistant"] = "user" if turn.speaker == "agent" else "assistant"
            messages.append(ChatMessage(role=role, content=turn.text))
        if not history or history[-1].text != question:
            messages.append(ChatMessage(role="user", content=question))

        chunks: list[str] = []
        try:
            async for chunk in self.llm.stream_chat(
                messages,
                tenant_id=tenant_id,
                temperature=0.2,
                max_tokens=220,
                timeout_seconds=20.0,
            ):
                if chunk.delta:
                    chunks.append(chunk.delta)
                if chunk.is_final and chunk.usage is not None:
                    self.total_cost_usd += chunk.usage.cost_usd
            text = "".join(chunks).strip()
            return text or self._scripted_answer(question, topic=topic)
        except (LLMBudgetExceededError, LLMProviderError):
            return self._scripted_answer(question, topic=topic)


async def run_simulated_interview(
    *,
    dialogue_manager: DialogueManager,
    employee: SimulatedEmployee,
    interviewer_name: str,
    seed: int,
    max_turns: int = 12,
    tenant_id: uuid.UUID | None = None,
) -> SimulatedTranscript:
    """Run a full text interview between DialogueManager and a SimulatedEmployee."""
    resolved_tenant = tenant_id or uuid.uuid4()
    interview_id = str(
        uuid.uuid5(uuid.NAMESPACE_DNS, f"{seed}:{interviewer_name}:{employee.persona.persona_id}")
    )
    state = DialogueState(
        process_name=employee.gt.process_name,
        language=employee.persona.preferred_language,
    )

    turns: list[SimulatedTurn] = []
    questions_asked = 0
    total_cost = 0.0

    start_res = await dialogue_manager.next_turn(
        None, state, tenant_id=resolved_tenant, action="start"
    )
    state = start_res.state
    if start_res.llm_usage is not None:
        total_cost += start_res.llm_usage.cost_usd

    turns.append(
        SimulatedTurn(
            turn_index=0,
            speaker="agent",
            text=start_res.agent_text,
            topic=start_res.topic,
        )
    )
    questions_asked += 1
    current_question = start_res.agent_text
    current_topic = start_res.topic

    turn_idx = 1
    while not state.completed and questions_asked < max_turns:
        emp_text = await employee.answer(
            current_question,
            topic=current_topic,
            history=turns,
            tenant_id=resolved_tenant,
        )
        turns.append(
            SimulatedTurn(
                turn_index=turn_idx,
                speaker="interviewee",
                text=emp_text,
                topic=current_topic,
            )
        )
        turn_idx += 1

        next_res = await dialogue_manager.next_turn(
            emp_text, state, tenant_id=resolved_tenant, action="answer"
        )
        state = next_res.state
        if next_res.llm_usage is not None:
            total_cost += next_res.llm_usage.cost_usd

        turns.append(
            SimulatedTurn(
                turn_index=turn_idx,
                speaker="agent",
                text=next_res.agent_text,
                topic=next_res.topic,
            )
        )
        turn_idx += 1
        if not next_res.ended:
            questions_asked += 1
        current_question = next_res.agent_text
        current_topic = next_res.topic
        if next_res.ended:
            break

    total_cost += employee.total_cost_usd
    llm_ref = dialogue_manager._llm
    llm_model = llm_ref.model_name if llm_ref is not None else None
    return SimulatedTranscript(
        interview_id=interview_id,
        persona_id=employee.persona.persona_id,
        role_id=employee.persona.role_id,
        role_label=employee.persona.role_label,
        interviewer_name=interviewer_name,
        seed=seed,
        mode=employee.mode,
        llm_model=llm_model,
        llm_prompt_version=dialogue_manager.PROMPT_VERSION,
        simulator_prompt_version=employee.PROMPT_VERSION,
        cost_usd=round(total_cost, 6),
        questions_asked=questions_asked,
        turns=turns,
    )
