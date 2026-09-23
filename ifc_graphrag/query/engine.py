from __future__ import annotations

import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Optional

import neo4j
from neo4j import Driver

from ifc_graphrag.constants import RELATIONSHIP_TYPES
from ifc_graphrag.query.answer_generator import AnswerGenerator, GroundedAnswer
from ifc_graphrag.query.generator import LLMQueryGenerator
from ifc_graphrag.query.profile import GENERAL, QueryProfile
from ifc_graphrag.query.validator import QueryValidator, ValidationResult
from ifc_graphrag.query.schema_dictionary import SchemaDictionary
from ifc_graphrag.query.schema_retriever import SchemaRetriever
from ifc_graphrag.query.tool_router import ToolCall, ToolRouter
from ifc_graphrag.query.tools import (
    ElementFilters,
    ElementRecord,
    count_elements,
    find_elements,
    get_element,
    get_model_summary,
    get_relationship_paths,
)


_NODE_LABEL_RE = re.compile(
    r"\((?:[a-zA-Z_]\w*)?\s*:\s*((?:[A-Za-z][A-Za-z0-9_]*)(?::[A-Za-z][A-Za-z0-9_]*)*)"
)
_REL_TYPE_RE = re.compile(r"\[\w*:([A-Z_]+(?:\|[A-Z_]+)*)\]")

_AUXILIARY_LABELS = {"Property", "Quantity", "Material", "Opening", "Element"}


@dataclass
class QueryResult:
    question: str
    tool_used: str
    tool_arguments: dict
    cypher: str
    records: list[dict]
    validation: ValidationResult
    needs_vector_search: bool = False
    error: Optional[str] = None
    message: Optional[str] = None
    answer: Optional[GroundedAnswer] = None


class QueryEngine:
    """
    Natural language → tool call → Neo4j results.

    An LLM function-calling step (ToolRouter) picks which tool answers a
    question — find_elements/count_elements, get_model_summary, get_element,
    get_relationship_paths, or a generate_cypher fallback for anything those
    can't express (grouped aggregation, quantity sums, or truly custom
    questions). AnswerGenerator then synthesizes a grounded NL answer from
    whatever came back. This replaces the previous keyword-based
    IntentClassifier + regex extraction routing.
    """

    def __init__(
        self,
        driver: Driver,
        database: str = "neo4j",
        llm_model: Optional[str] = None,
        llm_base_url: Optional[str] = None,
        llm_api_key: Optional[str] = None,
        profile: QueryProfile = GENERAL,
    ):
        self.driver = driver
        self.profile = profile
        self.database = profile.resolve_database(database)
        database = self.database
        self._max_validation_retries = 3

        self._schema_dict = SchemaDictionary()
        self._retriever = SchemaRetriever(driver, database=database)
        self._router = ToolRouter(
            self._retriever, model=llm_model, base_url=llm_base_url, api_key=llm_api_key
        )
        self._answer_generator = AnswerGenerator(
            model=llm_model, base_url=llm_base_url, api_key=llm_api_key
        )
        self._generator = LLMQueryGenerator(
            model=llm_model,
            base_url=llm_base_url,
            api_key=llm_api_key,
            driver=driver,
            database=database,
            system_prompt=profile.cypher_system_prompt,
        )
        self._validator = QueryValidator(driver=driver, database=database)
        self._sync_validator()

    @staticmethod
    @contextmanager
    def _step(name: str):
        print(f"  [{name}] ...", end=" ", flush=True)
        t0 = time.perf_counter()
        yield
        print(f"{time.perf_counter() - t0:.2f}s")

    def _sync_validator(self) -> None:
        """Keep validator label/relationship sets in sync with the live schema snapshot.
        Profiles without the static SchemaDictionary (C4) allow only what exists in their database."""
        labels = self._retriever.get_allowed_labels()
        rels = self._retriever.get_allowed_relationships()
        if self.profile.use_schema_dictionary:
            labels |= self._schema_dict.get_all_allowed_labels()
            rels |= self._schema_dict.get_all_allowed_relationships()
        self._validator.allowed_labels = labels
        self._validator.allowed_relationships = rels
        if not self.profile.use_schema_dictionary:
            self._generator.allowed_relationships = set(rels)
        self._validator.allowed_property_names = self._retriever.get_known_property_names()
        self._validator.allowed_quantity_names = self._retriever.get_known_quantity_names()

    def run(self, question: str) -> QueryResult:
        if self.profile.schema_context is not None:
            raise ValueError(
                f"QueryEngine.run() routes with the general-graph tools; for profile {self.profile.name} "
                "use ifc_graphrag.query.agent.IFCAgent.")
        print(f"\nQ: {question}")
        t_start = time.perf_counter()
        self._sync_validator()

        with self._step("route"):
            tool_call = self._router.select_tool(question)
        print(f"  >>> TOOL: {tool_call.tool_name}  args={tool_call.arguments}")

        result = self._dispatch(question, tool_call)

        with self._step("answer"):
            result.answer = self._answer_generator.generate_answer(question, result)

        print(
            f"  [total] {time.perf_counter() - t_start:.2f}s  →  "
            f"{len(result.records)} rows  [{result.tool_used}]"
        )
        return result

    # ── Routing ──────────────────────────────────────────────────────────────

    def _dispatch(self, question: str, tool_call: ToolCall) -> QueryResult:
        handlers = {
            "find_elements": self._run_find_elements_tool,
            "get_model_summary": self._run_get_model_summary_tool,
            "get_element": self._run_get_element_tool,
            "get_relationship_paths": self._run_get_relationship_paths_tool,
            "unsupported_semantic_query": self._run_unsupported_semantic_query,
        }
        handler = handlers.get(tool_call.tool_name)

        result: Optional[QueryResult] = None
        if handler is not None:
            try:
                result = handler(question, tool_call.arguments)
            except Exception as exc:
                print(f"  >>> {tool_call.tool_name} raised {exc!r} — falling back to LLM Cypher")
                result = None

        if result is None:
            return self._run_llm_cypher(question)

        result.tool_arguments = tool_call.arguments
        return result

    def _current_project_ids(self) -> list[str]:
        with self.driver.session(
            database=self.database,
            notifications_min_severity=neo4j.NotificationMinimumSeverity.OFF,
        ) as session:
            rows = session.run(
                "MATCH (n:GraphNode) WHERE n.is_current = true AND n.project_id IS NOT NULL "
                "RETURN DISTINCT n.project_id AS project_id"
            ).data()
        return [r["project_id"] for r in rows]

    def _resolve_single_target(
        self, question: str, project_id: str, name_contains: str, tool_used: str
    ) -> tuple[Optional[ElementRecord], Optional[QueryResult]]:
        """
        Resolves a free-text element reference to exactly one element.
        Returns (element, None) on success, or (None, degraded_result) when
        the answer should be a "not found"/"ambiguous" QueryResult instead —
        more useful to the caller than silently guessing or crashing.
        """
        candidates = find_elements(
            self.driver, self.database, project_id,
            filters=ElementFilters(name_contains=[name_contains], limit=3),
        )

        if candidates.count == 0:
            return None, QueryResult(
                question=question, tool_used=tool_used, tool_arguments={},
                cypher=candidates.cypher, records=[],
                validation=ValidationResult(is_valid=True, cypher=candidates.cypher),
                message=f"No element found matching {name_contains!r}.",
            )

        if candidates.count > 1:
            return None, QueryResult(
                question=question, tool_used="find_elements", tool_arguments={},
                cypher=candidates.cypher,
                records=[e.to_dict() for e in candidates.elements],
                validation=ValidationResult(is_valid=True, cypher=candidates.cypher),
                message=f"Multiple elements match {name_contains!r} — which one did you mean?",
            )

        return candidates.elements[0], None

    # ── Tool handlers (each returns None to signal "fall back to LLM Cypher") ──

    def _run_find_elements_tool(self, question: str, args: dict) -> Optional[QueryResult]:
        project_ids = self._current_project_ids()
        if len(project_ids) != 1:
            return None
        project_id = project_ids[0]

        material = args.get("material")
        name_contains = args.get("name_contains")

        filters = ElementFilters(
            element_type=args.get("element_type"),
            storey_name=args.get("storey_name"),
            is_external=args.get("is_external"),
            load_bearing=args.get("load_bearing"),
            material_values=[material] if material else None,
            name_contains=[name_contains] if name_contains else None,
        )

        if args.get("count_only"):
            total, cypher = count_elements(self.driver, self.database, project_id, filters=filters)
            return QueryResult(
                question=question, tool_used="count_elements", tool_arguments={},
                cypher=cypher, records=[{"element_count": total}],
                validation=ValidationResult(is_valid=True, cypher=cypher),
            )

        result = find_elements(self.driver, self.database, project_id, filters=filters)
        records = [e.to_dict() for e in result.elements]
        message = f"No elements matched filters: {result.filters_applied}" if not records else None
        return QueryResult(
            question=question, tool_used="find_elements", tool_arguments={},
            cypher=result.cypher, records=records,
            validation=ValidationResult(is_valid=True, cypher=result.cypher),
            message=message,
        )

    def _run_get_model_summary_tool(self, question: str, args: dict) -> Optional[QueryResult]:
        project_ids = self._current_project_ids()
        if len(project_ids) != 1:
            return None

        summary = get_model_summary(self.driver, self.database, project_ids[0])
        return QueryResult(
            question=question, tool_used="get_model_summary", tool_arguments={},
            cypher="", records=[summary.to_dict()],
            validation=ValidationResult(is_valid=True, cypher=""),
        )

    def _run_get_element_tool(self, question: str, args: dict) -> Optional[QueryResult]:
        name_contains = args.get("name_contains")
        if not name_contains:
            return None

        project_ids = self._current_project_ids()
        if len(project_ids) != 1:
            return None
        project_id = project_ids[0]

        target, degraded = self._resolve_single_target(question, project_id, name_contains, "get_element")
        if degraded is not None:
            return degraded

        detail = get_element(self.driver, self.database, project_id, target.global_id)
        if detail is None:
            return None

        return QueryResult(
            question=question, tool_used="get_element", tool_arguments={},
            cypher=f"[get_element] global_id={target.global_id!r}",
            records=[detail.to_dict()],
            validation=ValidationResult(is_valid=True, cypher=""),
        )

    def _run_get_relationship_paths_tool(self, question: str, args: dict) -> Optional[QueryResult]:
        name_contains = args.get("name_contains")
        if not name_contains:
            return None

        project_ids = self._current_project_ids()
        if len(project_ids) != 1:
            return None
        project_id = project_ids[0]

        target, degraded = self._resolve_single_target(
            question, project_id, name_contains, "get_relationship_paths"
        )
        if degraded is not None:
            return degraded

        requested_types = [
            rt for rt in (args.get("relationship_types") or []) if rt in RELATIONSHIP_TYPES
        ]
        rel_result = get_relationship_paths(
            self.driver, self.database, project_id, target.global_id,
            relationship_types=requested_types or None,
        )

        return QueryResult(
            question=question, tool_used="get_relationship_paths", tool_arguments={},
            cypher=f"[get_relationship_paths] global_id={target.global_id!r}",
            records=[r.to_dict() for r in rel_result.related],
            validation=ValidationResult(is_valid=True, cypher=""),
            message="No relationships found." if not rel_result.related else None,
        )

    def _run_unsupported_semantic_query(self, question: str, args: dict) -> QueryResult:
        reason = args.get("reason") or (
            "This question requires subjective/semantic judgment not backed by "
            "any structured field in this graph."
        )
        return QueryResult(
            question=question, tool_used="blocked", tool_arguments={},
            cypher="", records=[],
            validation=ValidationResult(is_valid=False, errors=[], warnings=[reason], cypher=""),
            needs_vector_search=True,
            error=reason,
        )

    # ── LLM-Cypher fallback (unchanged pipeline, minus intent-driven branching) ──

    def run_generated_cypher(self, question: str) -> QueryResult:
        """The LLM-Cypher fallback on its own (generate -> validate -> execute),
        using this engine's profile for schema context and prompt."""
        self._sync_validator()
        return self._run_llm_cypher(question)

    def _run_llm_cypher(self, question: str) -> QueryResult:
        with self._step("schema"):
            if self.profile.schema_context is not None:
                combined_context = (
                    self.profile.schema_context(self.driver, self.database, question)
                    + "\n\nNo structured tool matched this question directly — generate Cypher directly."
                )
            else:
                analysis = self._schema_dict.analyse_question(question)
                relevant_labels = set(analysis.labels) or None
                schema_context = self._retriever.get_context(
                    question, intent=None, relevant_labels=relevant_labels
                )["schema"]
                combined_context = self._build_context(schema_context, analysis.relevant_context)

        with self._step("resolve"):
            resolved = self._resolve_for_query(question) if self.profile.resolve_db_values else {}
        if resolved:
            print(f"     → {list(resolved.keys())}")

        with self._step("generate"):
            try:
                cypher = self._generator.generate_cypher(
                    question=question,
                    schema_context=combined_context,
                    resolved_values=resolved,
                )
            except ValueError as exc:
                print("FAILED")
                return QueryResult(
                    question=question, tool_used="llm_cypher", tool_arguments={},
                    cypher="", records=[],
                    validation=ValidationResult(is_valid=False, errors=[str(exc)], warnings=[], cypher=""),
                    error=str(exc),
                )

        with self._step("validate"):
            validation = self._validator.validate(cypher, run_explain=True)
            attempt = 1
            while not validation.is_valid and attempt < self._max_validation_retries:
                feedback = (
                    f"The previous query failed validation:\n{cypher}\n\n"
                    "Errors:\n" + "\n".join(f"- {e}" for e in validation.errors) +
                    "\n\nFix these issues and return one corrected, valid read-only Cypher query."
                )
                try:
                    cypher = self._generator.generate_cypher(
                        question=question,
                        schema_context=combined_context,
                        resolved_values=resolved,
                        feedback=feedback,
                    )
                except ValueError:
                    break
                validation = self._validator.validate(cypher, run_explain=True)
                attempt += 1
        if not validation.is_valid:
            return QueryResult(
                question=question, tool_used="llm_cypher", tool_arguments={},
                cypher=cypher, records=[],
                validation=validation, error="; ".join(validation.errors),
            )

        try:
            records = self._execute(cypher)
        except Exception as exc:
            return QueryResult(
                question=question, tool_used="llm_cypher", tool_arguments={},
                cypher=cypher, records=[],
                validation=validation, error=str(exc),
            )

        message = self._explain_empty_result(cypher) if not records else None

        return QueryResult(
            question=question, tool_used="llm_cypher", tool_arguments={},
            cypher=cypher, records=records,
            validation=validation, message=message,
        )

    def _resolve_for_query(self, question: str) -> dict:
        """Map question terms to actual DB values (sem_material, Material.name, etc.) for the LLM-Cypher fallback."""
        candidates = {}

        if self._retriever.material_names:
            candidates["Material.name"] = self._retriever.material_names
        # sem_material is a normalized vocabulary so the resolver can expand
        # "concrete" → ["concrete", "reinforced_concrete", ...]
        sem_material = self._retriever.sem_field_values.get("sem_material")
        if sem_material:
            candidates["Element.sem_material"] = sem_material

        if self._retriever.property_names:
            candidates["Property.name"] = self._retriever.property_names

        sem_shape = self._retriever.sem_field_values.get("sem_shape")
        if sem_shape:
            candidates["Element.sem_shape"] = sem_shape

        sample_names = None
        if self._retriever.element_name_samples:
            relevant_labels = set(self._schema_dict.find_element_labels(question))
            sample_names = [
                name
                for category, names in self._retriever.element_name_samples.items()
                if not relevant_labels or category in relevant_labels
                for name in names
            ]

        if not candidates and not sample_names:
            return {}

        return self._generator.resolve_db_values(question, candidates, sample_names=sample_names)

    @staticmethod
    def _build_context(schema_context: str, semantic_context: str) -> str:
        return (
            f"Database schema:\n{schema_context}\n\n"
            f"Semantic IFC dictionary:\n{semantic_context}\n\n"
            "No structured tool matched this question directly — generate Cypher directly."
        )

    def _execute(self, cypher: str, parameters: Optional[dict] = None) -> list[dict]:
        with self.driver.session(
            database=self.database,
            notifications_min_severity=neo4j.NotificationMinimumSeverity.OFF,
        ) as session:
            result = session.run(cypher, parameters or {})
            return [dict(record) for record in result]

    def _explain_empty_result(self, cypher: str) -> str:
        live_labels = self._retriever.get_allowed_labels()
        live_rels = self._retriever.get_allowed_relationships()

        used_labels = {
            label.strip()
            for m in _NODE_LABEL_RE.finditer(cypher)
            for label in m.group(1).split(":")
            if label.strip()
        }
        used_rels = {
            rel.strip()
            for m in _REL_TYPE_RE.finditer(cypher.upper())
            for rel in m.group(1).split("|")
            if rel.strip()
        }

        missing_labels = used_labels - live_labels - _AUXILIARY_LABELS
        missing_rels = used_rels - live_rels

        parts: list[str] = []
        if missing_labels:
            parts.append(f"This model has no {', '.join(sorted(missing_labels))} elements.")
        if missing_rels:
            parts.append(f"No {', '.join(sorted(missing_rels))} data is stored for any element.")

        available = sorted(live_labels - _AUXILIARY_LABELS - {"Storey"})
        if available:
            parts.append(f"Available element types: {', '.join(available)}.")

        if re.search(r"\bsem_\w+\b", cypher) and not self._retriever.has_semantic_fields:
            parts.append(
                "The query used semantic fields (sem_*) but the graph has not been enriched yet. "
                "Re-ingest the IFC file with SemanticEnricher enabled to populate these fields."
            )

        if not parts:
            parts.append("The query executed but found no matching data.")

        return " ".join(parts)


if __name__ == "__main__":
    from neo4j import GraphDatabase
    from ifc_graphrag.config import Config

    cfg = Config.from_env()
    driver = GraphDatabase.driver(cfg.neo4j_uri, auth=(cfg.neo4j_user, cfg.neo4j_password))
    engine = QueryEngine(
        driver=driver,
        database=cfg.neo4j_database,
        llm_model=cfg.llm_model,
        llm_base_url=cfg.llm_base_url,
        llm_api_key=cfg.llm_api_key,
    )

    questions = [
        "哪些牆使用混凝土",
    ]

    for q in questions:
        result = engine.run(q)
        print(f"  Tool:    {result.tool_used}  args={result.tool_arguments}")
        print(f"  Cypher:  {result.cypher}")
        if result.error:
            print(f"  Error:   {result.error}")
        else:
            print(f"  Records: {len(result.records)} rows")
            for row in result.records[:3]:
                print(f"    {row}")
        if result.answer:
            print(f"  Answer:  {result.answer.answer}")

    driver.close()
