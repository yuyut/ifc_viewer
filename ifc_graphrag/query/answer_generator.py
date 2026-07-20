from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Optional

from dotenv import load_dotenv
from openai import OpenAI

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
    ):
        self._client: Optional[OpenAI] = None
        self._model: Optional[str] = None

        resolved_key = api_key or os.getenv("GROQ_API_KEY")
        if resolved_key:
            self._model = model or os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
            self._client = OpenAI(
                base_url=base_url or os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
                api_key=resolved_key,
            )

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

    def _fallback_answer(self, result: "QueryResult") -> str:
        if result.error:
            return f"I couldn't answer that: {result.error}"
        if not result.records:
            return result.message or "No matching data was found."
        return f"Found {len(result.records)} matching record(s)."
