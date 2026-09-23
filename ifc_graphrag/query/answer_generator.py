from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Optional

from dotenv import load_dotenv
from openai import OpenAI

from ifc_graphrag.config import resolve_llm

if TYPE_CHECKING:
    from ifc_graphrag.query.engine import QueryResult

load_dotenv()

_MAX_RECORDS_IN_PROMPT = 20


@dataclass
class SourceRef:
    file: Optional[str]
    revision: Optional[str]
    project_id: Optional[str]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GroundedAnswer:
    answer: str
    tool_used: str
    evidence: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    confidence: str = "medium"
    missing_information: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "tool_used": self.tool_used,
            "evidence": self.evidence,
            "sources": [s.to_dict() for s in self.sources],
            "confidence": self.confidence,
            "missing_information": self.missing_information,
        }


_SYSTEM_PROMPT = """
You answer questions about an IFC building model using ONLY the retrieved data
given below — rows already fetched from a graph database. Write a concise,
direct natural-language answer. Cite specific elements by name and/or
global_id where relevant. Never invent a value, count, or element that is not
present in the data. If the data is empty, say so plainly and explain why, if
a reason is given. Do not mention Cypher, the database, or internal tool
names in your answer.
""".strip()


class AnswerGenerator:
    """
    Turns an already-executed QueryResult into a grounded natural-language
    answer with citations — the "generation" half of GraphRAG that was
    previously missing (the pipeline retrieved data but never answered).
    The LLM only summarizes data already retrieved; it never picks the data
    or invents facts not present in result.records.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        client=None,
    ):
        self._client: Optional[OpenAI] = None
        self._model: Optional[str] = None
        self.last_usage: Optional[dict] = None

        resolved_model, resolved_url, resolved_key = resolve_llm(model, base_url, api_key)
        if client is not None:
            self._client = client
            self._model = resolved_model
        elif resolved_key:
            self._model = resolved_model
            self._client = OpenAI(base_url=resolved_url, api_key=resolved_key)

    def generate_answer(self, question: str, result: "QueryResult") -> GroundedAnswer:
        missing_information = []
        if result.error:
            missing_information.append(result.error)
        elif result.message and not result.records:
            missing_information.append(result.message)

        return GroundedAnswer(
            answer=self._synthesize(question, result),
            tool_used=result.tool_used,
            evidence=result.records[:5],
            sources=self._extract_sources(result.records),
            confidence=self._compute_confidence(result),
            missing_information=missing_information,
        )

    def _compute_confidence(self, result: "QueryResult") -> str:
        """
        Deterministic, not LLM-judged — avoids a second unreliable call.
        "low" on error, "medium" for the LLM-Cypher fallback or an empty
        (but not erroring) result, "high" for a deterministic tool that
        actually returned data.
        """
        if result.error:
            return "low"
        if result.tool_used == "llm_cypher" or not result.records:
            return "medium"
        return "high"

    def _extract_sources(self, records: list) -> list:
        seen = set()
        sources = []
        for row in records:
            file = row.get("source_file") if isinstance(row, dict) else None
            if not file:
                continue
            revision = row.get("model_version")
            project = row.get("project_id")
            key = (file, revision, project)
            if key in seen:
                continue
            seen.add(key)
            sources.append(SourceRef(file=file, revision=revision, project_id=project))
        return sources

    def _synthesize(self, question: str, result: "QueryResult") -> str:
        if self._client is None:
            return self._fallback_answer(result)

        records = result.records
        records_json = json.dumps(records[:_MAX_RECORDS_IN_PROMPT], default=str)
        more_note = ""
        if len(records) > _MAX_RECORDS_IN_PROMPT:
            more_note = (
                f"\n({len(records) - _MAX_RECORDS_IN_PROMPT} more row(s) not shown, "
                f"{len(records)} total.)"
            )

        context_parts = [
            f"Question: {question}",
        ]
        if result.tool_arguments:
            context_parts.append(
                f"This data was already retrieved using these filters/arguments — "
                f"every row already satisfies them, that's WHY they're in the result set "
                f"(e.g. if is_external=true is here, every row below IS external, even "
                f"though the row itself may not repeat that field): {result.tool_arguments}"
            )
        context_parts.append(f"Retrieved data ({len(records)} row(s)):\n{records_json}{more_note}")
        if result.message:
            context_parts.append(f"Note: {result.message}")
        if result.error:
            context_parts.append(f"Error: {result.error}")

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": "\n\n".join(context_parts)},
                ],
            )
            text = (response.choices[0].message.content or "").strip()
            return text or self._fallback_answer(result)
        except Exception:
            return self._fallback_answer(result)

    # ── multi-step (agent) answers ────────────────────────────────────────────

    def generate_from_steps(self, question: str, steps: list, addendum: str = "") -> GroundedAnswer:
        """
        Grounded answer over the results of several tool calls (IFCAgent).
        `steps` are c4_tools.ToolOutput-like objects (tool, arguments, records,
        message, error, derived, meta). The LLM sees only those results.
        """
        # tool messages only ever report absence / ambiguity ("no X is modelled")
        missing = [f"{s.tool}: {s.message}" for s in steps if s.message]
        missing += [f"{s.tool}: {s.error}" for s in steps if s.error]
        self.last_usage = None
        answer = self._synthesize_steps(question, steps, addendum) if self._client else None
        if not answer:
            answer = self._fallback_steps_answer(steps)
        return GroundedAnswer(
            answer=answer,
            tool_used="agent:" + ",".join(s.tool for s in steps),
            evidence=[],
            sources=self._extract_step_sources(steps),
            confidence=self._steps_confidence(steps),
            missing_information=missing,
        )

    @staticmethod
    def _steps_confidence(steps: list) -> str:
        with_data = [s for s in steps if s.records and not s.error]
        if not with_data:
            return "low"
        if any(s.tool == "generate_cypher" or s.derived for s in with_data):
            return "medium"
        return "high"

    @staticmethod
    def _extract_step_sources(steps: list) -> list:
        seen, out = set(), []

        def walk(x):
            if isinstance(x, dict):
                f = x.get("source_filename")
                if f and (f, x.get("source_tag")) not in seen:
                    seen.add((f, x.get("source_tag")))
                    out.append(SourceRef(file=f, revision=None, project_id=x.get("source_tag")))
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
        for s in steps:
            walk(s.records)
        return out

    def _synthesize_steps(self, question: str, steps: list, addendum: str) -> Optional[str]:
        parts = [f"Question: {question}"]
        for i, s in enumerate(steps, 1):
            recs = s.records[:_MAX_RECORDS_IN_PROMPT]
            block = [f"Step {i}: {s.tool} arguments={json.dumps(s.arguments, ensure_ascii=False, default=str)}",
                     f"derived={s.derived} rows={len(s.records)}{' (truncated)' if s.truncated else ''}"]
            if s.meta:
                block.append("notes: " + json.dumps(s.meta, ensure_ascii=False, default=str))
            if s.message:
                block.append(f"message: {s.message}")
            if s.error:
                block.append(f"error: {s.error}")
            block.append("data: " + json.dumps(recs, ensure_ascii=False, default=str))
            if len(s.records) > len(recs):
                block.append(f"({len(s.records) - len(recs)} more row(s) not shown)")
            parts.append("\n".join(block))
        system = _SYSTEM_PROMPT + ("\n\n" + addendum if addendum else "")
        try:
            response = self._client.chat.completions.create(
                model=self._model, temperature=0.0,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": "\n\n".join(parts)}],
            )
            usage = getattr(response, "usage", None)
            if usage is not None:
                self.last_usage = {"prompt_tokens": getattr(usage, "prompt_tokens", None),
                                   "completion_tokens": getattr(usage, "completion_tokens", None)}
            return (response.choices[0].message.content or "").strip() or None
        except Exception:
            return None

    @staticmethod
    def _fallback_steps_answer(steps: list) -> str:
        if not steps:
            return "No data was retrieved, so the question cannot be answered from the graph."
        lines = []
        for s in steps:
            if s.error:
                lines.append(f"{s.tool}: failed ({s.error})")
            elif not s.records:
                lines.append(f"{s.tool}: no data ({s.message or 'empty result'})")
            else:
                lines.append(f"{s.tool}: {len(s.records)} record(s)" + (" [derived from geometry]" if s.derived else ""))
        return "\n".join(lines)

    def _fallback_answer(self, result: "QueryResult") -> str:
        if result.error:
            return f"I couldn't answer that: {result.error}"
        if not result.records:
            return result.message or "No matching data was found."
        return f"Found {len(result.records)} matching record(s)."
