"""
IFCAgent: a small, explicit multi-step loop over the C4 IFC graph.

    question -> [LLM picks one tool -> run it -> result back to LLM] x <= MAX_TOOL_CALLS
             -> AnswerGenerator.generate_from_steps() -> AgentResult

The LLM only chooses the next action (a tool + arguments, or "answer"); every
fact comes from a deterministic tool in c4_tools.py, or from the existing
LLM-Cypher path (QueryEngine.run_generated_cypher: generate -> QueryValidator
-> execute), exposed as the tool `generate_cypher`. No reasoning text is
stored; the trace holds only operational data (tool, arguments, record count,
source models, derived flag, latency, error), which is what the C1-C4
comparison counts.

    agent = IFCAgent(driver)                      # profile C4, database c4-ifc
    result = agent.run("Which bathrooms overlap lowered structural slabs?")
    result.answer, result.tool_steps, result.trace()
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, List, Optional

from neo4j import Driver
from neo4j.graph import Node, Relationship

from ifc_graphrag.config import GROQ_BASE_URL, resolve_llm  # noqa: F401  (re-exported)
from ifc_graphrag.query.answer_generator import AnswerGenerator
from ifc_graphrag.query.c4_tools import C4Tools, ToolOutput, _clean
from ifc_graphrag.query.profile import C4, C4_AGENT_SYSTEM_PROMPT, QueryProfile, assert_c4_clean

MAX_TOOL_CALLS = 4
_MAX_RESULT_CHARS = 9000     # per tool result sent back to the planner
_MAX_RECORDS_TO_PLANNER = 25
_MAX_EVIDENCE = 300
_ENTITY_KEYS = ("entity_key", "global_id", "ifc_class", "name", "long_name", "object_type",
                "predefined_type", "source_tag", "source_filename")

GENERATE_CYPHER_SCHEMA = {"type": "function", "function": {
    "name": "generate_cypher",
    "description": ("Last resort: write and run a validated read-only Cypher query for a question no other tool "
                    "can express (unusual joins or aggregations). Pass the precise sub-question to answer."),
    "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}}}


@dataclass
class ToolStep:
    step: int
    tool: str
    arguments: dict
    summary: str
    record_count: int
    source_models: List[str]
    derived: bool
    latency_ms: float
    error: Optional[str] = None
    message: Optional[str] = None
    cypher: str = ""
    truncated: bool = False
    meta: dict = field(default_factory=dict)
    records: List[dict] = field(default_factory=list)

    @property
    def action(self) -> dict:
        return {"action": "tool", "tool": self.tool, "arguments": self.arguments}


@dataclass
class EvidenceItem:
    step: int
    entity_key: Optional[str]
    global_id: Optional[str]
    ifc_class: Optional[str]
    name: Optional[str]
    source_tag: Optional[str]
    source_filename: Optional[str]
    relevant_values: dict
    derived: bool


@dataclass
class AgentResult:
    question: str
    answer: str
    evidence: List[EvidenceItem]
    tool_steps: List[ToolStep]
    tool_call_count: int
    source_models: List[str]
    warnings: List[str]
    status: str                     # answered | no_evidence | max_tool_calls | error
    profile: str
    database: str
    research_evidence: bool
    confidence: str = "low"
    missing_information: List[str] = field(default_factory=list)
    token_usage: dict = field(default_factory=dict)

    def trace(self) -> List[dict]:
        return [{"step": s.step, "tool": s.tool, "arguments": s.arguments, "summary": s.summary,
                 "record_count": s.record_count, "derived": s.derived, "source_models": s.source_models,
                 "latency_ms": s.latency_ms, "error": s.error} for s in self.tool_steps]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["trace"] = self.trace()
        return d


def _neo4j_to_plain(x):
    if isinstance(x, Node):
        return {"labels": sorted(x.labels), **dict(x)}
    if isinstance(x, Relationship):
        return {"type": x.type, **dict(x)}
    if isinstance(x, dict):
        return {k: _neo4j_to_plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_neo4j_to_plain(v) for v in x]
    return x


def _summarize(out: ToolOutput) -> str:
    args = ", ".join(f"{k}={v!r}" for k, v in out.arguments.items())
    s = f"{out.tool}({args}) -> {len(out.records)} record(s)"
    if out.derived:
        s += " [derived]"
    if out.error:
        s += f" ERROR: {out.error[:120]}"
    elif out.message and not out.records:
        s += f" ({out.message[:120]})"
    return s


class IFCAgent:
    def __init__(
        self,
        driver: Driver,
        database: Optional[str] = None,
        profile: QueryProfile = C4,
        llm_model: Optional[str] = None,
        llm_base_url: Optional[str] = None,
        llm_api_key: Optional[str] = None,
        client=None,
        max_tool_calls: int = MAX_TOOL_CALLS,
    ):
        if profile.schema_context is None:
            raise ValueError("IFCAgent needs a C4-style profile (C4 or C4_TEST).")
        self.profile = profile
        self.database = profile.resolve_database(database)
        self.driver = driver
        self.max_tool_calls = max_tool_calls
        self.tools = C4Tools(driver, self.database)
        self._model, base_url, api_key = resolve_llm(llm_model, llm_base_url, llm_api_key)
        self._llm_args = dict(model=self._model, base_url=base_url, api_key=api_key)
        self._client = client if client is not None else self._make_client(base_url, api_key)
        self.answer_generator = AnswerGenerator(model=self._model, base_url=base_url,
                                                api_key=api_key, client=client)
        self._engine = None
        self.system_prompt = C4_AGENT_SYSTEM_PROMPT.format(max_calls=max_tool_calls)
        self.tool_schemas = self.tools.openai_schemas() + [GENERATE_CYPHER_SCHEMA]
        if profile.enforce_isolation:
            assert_c4_clean(self.system_prompt)
            assert_c4_clean(json.dumps(self.tool_schemas, ensure_ascii=False))
            assert_c4_clean(profile.answer_addendum)
            assert_c4_clean(profile.cypher_system_prompt or "")

    @staticmethod
    def _make_client(base_url, api_key):
        if not api_key:
            return None
        from openai import OpenAI
        return OpenAI(base_url=base_url, api_key=api_key)

    # ── generated-Cypher fallback (existing pipeline) ─────────────────────────

    @property
    def engine(self):
        if self._engine is None:
            from ifc_graphrag.query.engine import QueryEngine
            self._engine = QueryEngine(self.driver, database=self.database, llm_model=self._model,
                                       llm_base_url=self._llm_args["base_url"],
                                       llm_api_key=self._llm_args["api_key"] or "unset",
                                       profile=self.profile)
        return self._engine

    def _generate_cypher(self, args: dict) -> ToolOutput:
        sub_q = args.get("question") or ""
        t0 = time.perf_counter()
        if not sub_q:
            return ToolOutput("generate_cypher", args, error="A question argument is required.")
        res = self.engine.run_generated_cypher(sub_q)
        records = _clean(_neo4j_to_plain(res.records))
        derived = ("derived" in res.cypher or "drv_" in res.cypher
                   or any(isinstance(r, dict) and r.get("derived") is True for r in records))
        return ToolOutput("generate_cypher", {"question": sub_q}, records=records, cypher=res.cypher,
                          error=res.error, message=res.message, derived=derived,
                          meta={"validation_warnings": res.validation.warnings,
                                "validated": res.validation.is_valid},
                          latency_ms=round((time.perf_counter() - t0) * 1000, 1))

    # ── loop ──────────────────────────────────────────────────────────────────

    def _execute(self, name: str, arguments: dict) -> ToolOutput:
        if name == "generate_cypher":
            try:
                return self._generate_cypher(arguments)
            except Exception as exc:
                return ToolOutput("generate_cypher", arguments, error=f"generation failed: {exc}")
        return self.tools.call(name, arguments)

    @staticmethod
    def _result_for_planner(out: ToolOutput) -> str:
        payload = {"record_count": len(out.records), "truncated": out.truncated, "derived": out.derived,
                   "message": out.message, "error": out.error, "notes": out.meta,
                   "records": out.records[:_MAX_RECORDS_TO_PLANNER]}
        text = json.dumps(payload, ensure_ascii=False, default=str)
        if len(text) > _MAX_RESULT_CHARS:
            text = text[:_MAX_RESULT_CHARS] + '..." [result shortened; ask a narrower question]'
        return text

    def run(self, question: str) -> AgentResult:
        steps: List[ToolStep] = []
        outputs: List[ToolOutput] = []
        warnings: List[str] = []
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "llm_calls": 0}
        status = "answered"
        planner_retries = 1
        messages: List[dict] = [{"role": "system", "content": self.system_prompt},
                                {"role": "user", "content": question}]

        if self._client is None:
            warnings.append("No LLM is configured (GROQ_API_KEY / LLM_API_KEY); no tools were planned.")
            status = "error"
        while self._client is not None:
            if len(steps) >= self.max_tool_calls:
                status = "max_tool_calls"
                warnings.append(f"Stopped after the maximum of {self.max_tool_calls} tool calls; "
                                "the answer uses only the evidence gathered so far.")
                break
            try:
                resp = self._client.chat.completions.create(
                    model=self._model, temperature=0.0, messages=messages,
                    tools=self.tool_schemas, tool_choice="auto")
            except Exception as exc:
                # Some providers reject a call to a tool that does not exist
                # server-side; tell the planner once and let it choose again.
                if planner_retries > 0:
                    planner_retries -= 1
                    warnings.append(f"Planner call rejected, retried once: {str(exc)[:200]}")
                    messages.append({"role": "user", "content": (
                        f"That request was rejected ({str(exc)[:300]}). Call only one of the provided tools, "
                        f"by exact name: {', '.join(t['function']['name'] for t in self.tool_schemas)}.")})
                    continue
                warnings.append(f"Planner LLM call failed: {exc}")
                status = "error"
                break
            u = getattr(resp, "usage", None)
            usage["llm_calls"] += 1
            if u is not None:
                usage["prompt_tokens"] += getattr(u, "prompt_tokens", 0) or 0
                usage["completion_tokens"] += getattr(u, "completion_tokens", 0) or 0
            msg = resp.choices[0].message
            calls = list(getattr(msg, "tool_calls", None) or [])
            if not calls:
                break                                   # action: answer
            messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.function.name,
                                                               "arguments": c.function.arguments or "{}"}}
                for c in calls]})
            for c in calls:
                if len(steps) >= self.max_tool_calls:
                    messages.append({"role": "tool", "tool_call_id": c.id,
                                     "content": '{"error": "tool-call limit reached; not executed"}'})
                    continue
                try:
                    args = json.loads(c.function.arguments or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("arguments must be a JSON object")
                    out = self._execute(c.function.name, args)
                except (json.JSONDecodeError, ValueError) as exc:
                    out = ToolOutput(c.function.name, {}, error=f"invalid arguments: {exc}")
                outputs.append(out)
                steps.append(ToolStep(
                    step=len(steps) + 1, tool=out.tool, arguments=out.arguments, summary=_summarize(out),
                    record_count=len(out.records), source_models=out.source_models, derived=out.derived,
                    latency_ms=out.latency_ms, error=out.error, message=out.message, cypher=out.cypher,
                    truncated=out.truncated, meta=out.meta, records=out.records))
                messages.append({"role": "tool", "tool_call_id": c.id, "content": self._result_for_planner(out)})

        grounded = self.answer_generator.generate_from_steps(question, outputs, self.profile.answer_addendum)
        if self.answer_generator.last_usage:
            usage["llm_calls"] += 1
            usage["prompt_tokens"] += self.answer_generator.last_usage.get("prompt_tokens") or 0
            usage["completion_tokens"] += self.answer_generator.last_usage.get("completion_tokens") or 0

        if status == "answered":
            if not steps:
                status = "no_evidence"
            elif all(s.error for s in steps):
                status = "error"
            elif not any(s.records and not s.error for s in steps):
                status = "no_evidence"

        sources = sorted({t for s in steps for t in s.source_models})
        warnings += self._warnings(steps, sources)
        return AgentResult(
            question=question, answer=grounded.answer, evidence=self._evidence(steps),
            tool_steps=steps, tool_call_count=len(steps), source_models=sources, warnings=warnings,
            status=status, profile=self.profile.name, database=self.database,
            research_evidence=self.profile.research_evidence, confidence=grounded.confidence,
            missing_information=grounded.missing_information, token_usage=usage)

    # ── result assembly ─────────────────────────────────────────────────────────

    def _warnings(self, steps: List[ToolStep], sources: List[str]) -> List[str]:
        w = []
        derived = sorted({s.tool for s in steps if s.derived and s.records})
        if derived:
            w.append(f"Evidence from {derived} is derived from model geometry during graph preprocessing; "
                     "it is not an IFC-authored relationship.")
        if any(s.tool == "get_nearest_shaft_door" and s.records for s in steps):
            w.append("Shaft-access doors are used only as a proxy location; the graph holds no modelled stack there.")
        if len(sources) > 1:
            w.append(f"Evidence comes from {len(sources)} source models {sources}; values are reported per model.")
        conflicts = sum(len(s.records) for s in steps if s.tool == "compare_slabs_across_models")
        if conflicts:
            w.append(f"Source models disagree on {conflicts} slab pair(s); both values are kept.")
        if any(s.tool == "generate_cypher" and not s.error for s in steps):
            w.append("Part of the evidence came from LLM-generated Cypher (validated, read-only).")
        w += [f"{s.tool} failed: {s.error}" for s in steps if s.error]
        if not self.profile.research_evidence:
            w.append(f"Database {self.database!r} is a synthetic test fixture: not study evidence.")
        return w

    @staticmethod
    def _evidence(steps: List[ToolStep]) -> List[EvidenceItem]:
        out: List[EvidenceItem] = []
        seen = set()

        def entities(x):
            if isinstance(x, dict):
                if x.get("entity_key"):
                    yield x
                for v in x.values():
                    yield from entities(v)
            elif isinstance(x, list):
                for v in x:
                    yield from entities(v)

        for s in steps:
            for rec in s.records:
                if not isinstance(rec, dict):
                    continue
                values = {k: v for k, v in rec.items() if not isinstance(v, (dict, list)) and k not in _ENTITY_KEYS}
                for e in entities(rec):
                    key = (s.step, e["entity_key"])
                    if key in seen or len(out) >= _MAX_EVIDENCE:
                        continue
                    seen.add(key)
                    out.append(EvidenceItem(
                        step=s.step, entity_key=e.get("entity_key"), global_id=e.get("global_id"),
                        ifc_class=e.get("ifc_class"), name=e.get("name") or e.get("long_name"),
                        source_tag=e.get("source_tag"), source_filename=e.get("source_filename"),
                        relevant_values=values, derived=bool(s.derived or rec.get("derived"))))
        return out
