from __future__ import annotations

import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Optional

import neo4j
from neo4j import Driver

from ifc_graphrag.query.classifier import IntentClassifier, IntentResult, QueryIntent
from ifc_graphrag.query.generator import LLMQueryGenerator
from ifc_graphrag.query.validator import QueryValidator, ValidationResult
from ifc_graphrag.query.schema_dictionary import SchemaDictionary
from ifc_graphrag.query.schema_retriever import SchemaRetriever


_NODE_LABEL_RE = re.compile(
    r"\((?:[a-zA-Z_]\w*)?\s*:\s*((?:[A-Za-z][A-Za-z0-9_]*)(?::[A-Za-z][A-Za-z0-9_]*)*)"
)
_REL_TYPE_RE = re.compile(r"\[\w*:([A-Z_]+(?:\|[A-Z_]+)*)\]")

_AUXILIARY_LABELS = {"Property", "Quantity", "Material", "Opening", "Element"}


@dataclass
class QueryResult:
    question: str
    intent: IntentResult
    cypher: str
    records: list[dict]
    validation: ValidationResult
    needs_vector_search: bool = False
    error: Optional[str] = None
    message: Optional[str] = None


class QueryEngine:
    """Natural language → Cypher → Neo4j results."""

    def __init__(
        self,
        driver: Driver,
        database: str = "neo4j",
        llm_model: Optional[str] = None,
        llm_base_url: Optional[str] = None,
        llm_api_key: Optional[str] = None,
    ):
        self.driver = driver
        self.database = database

        self._schema_dict = SchemaDictionary()
        self._retriever = SchemaRetriever(driver, database=database)
        self._classifier = IntentClassifier(
            model=llm_model,
            base_url=llm_base_url,
            api_key=llm_api_key,
        )
        self._generator = LLMQueryGenerator(
            model=llm_model,
            base_url=llm_base_url,
            api_key=llm_api_key,
            driver=driver,
            database=database,
        )
        self._validator = QueryValidator(
            allowed_labels=self._retriever.get_allowed_labels() | self._schema_dict.get_all_allowed_labels(),
            allowed_relationships=self._retriever.get_allowed_relationships() | self._schema_dict.get_all_allowed_relationships(),
            allowed_property_names=self._retriever.get_known_property_names(),
            allowed_quantity_names=self._retriever.get_known_quantity_names(),
            driver=driver,
            database=database,
        )

    @staticmethod
    @contextmanager
    def _step(name: str):
        print(f"  [{name}] ...", end=" ", flush=True)
        t0 = time.perf_counter()
        yield
        print(f"{time.perf_counter() - t0:.2f}s")

    def run(self, question: str) -> QueryResult:
        print(f"\nQ: {question}")
        t_start = time.perf_counter()

        with self._step("intent"):
            intent = self._classifier.classify(question)
        print(f"     → {intent.intent.value} (conf={intent.confidence})")

        needs_vector = IntentClassifier.needs_vector_search(intent.intent)

        # TODO: implement embedding_index.py for fuzzy/similarity queries
        # For now, fall back to sem_* fields when they exist; block otherwise.
        if intent.intent == QueryIntent.FUZZY_SEMANTIC_QUERY:
            if not self._retriever.has_semantic_fields:
                return QueryResult(
                    question=question,
                    intent=intent,
                    cypher="",
                    records=[],
                    validation=ValidationResult(
                        is_valid=False,
                        errors=[],
                        warnings=["This question needs semantic/vector search, which is not implemented yet."],
                        cypher="",
                    ),
                    needs_vector_search=True,
                    error="This question requires semantic/vector search before Cypher generation.",
                )
            needs_vector = True

        with self._step("schema"):
            relevant_labels = set(self._schema_dict.find_element_labels(question)) or None
            semantic_context = self._schema_dict.get_relevant_context(question)
            schema_context = self._retriever.get_context(
                question, intent=intent.intent, relevant_labels=relevant_labels
            )["schema"]
            combined_context = self._build_context(intent, schema_context, semantic_context)

        with self._step("resolve"):
            resolved = self._resolve_for_query(question, intent)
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
                    question=question,
                    intent=intent,
                    cypher="",
                    records=[],
                    validation=ValidationResult(is_valid=False, errors=[str(exc)], warnings=[], cypher=""),
                    needs_vector_search=needs_vector,
                    error=str(exc),
                )

        with self._step("validate"):
            validation = self._validator.validate(cypher, run_explain=True)
        if not validation.is_valid:
            return QueryResult(
                question=question,
                intent=intent,
                cypher=cypher,
                records=[],
                validation=validation,
                needs_vector_search=needs_vector,
                error="; ".join(validation.errors),
            )

        try:
            records = self._execute(cypher)
        except Exception as exc:
            return QueryResult(
                question=question,
                intent=intent,
                cypher=cypher,
                records=[],
                validation=validation,
                needs_vector_search=needs_vector,
                error=str(exc),
            )

        message = self._explain_empty_result(cypher) if not records else None

        print(f"  [total] {time.perf_counter() - t_start:.2f}s  →  {len(records)} rows")

        return QueryResult(
            question=question,
            intent=intent,
            cypher=cypher,
            records=records,
            validation=validation,
            needs_vector_search=needs_vector,
            message=message,
        )

    def _resolve_for_query(self, question: str, intent: IntentResult) -> dict:
        """Map question terms to actual DB values (sem_material, Material.name, etc.)."""
        candidates = {}

        if intent.intent in (QueryIntent.MATERIAL_QUERY, QueryIntent.HYBRID_QUERY):
            if self._retriever.material_names:
                candidates["Material.name"] = self._retriever.material_names
            # sem_material is a normalized vocabulary so the resolver can expand
            # "concrete" → ["concrete", "reinforced_concrete", ...]
            sem_material = self._retriever.sem_field_values.get("sem_material")
            if sem_material:
                candidates["Element.sem_material"] = sem_material

        if intent.intent in (QueryIntent.PROPERTY_FILTER, QueryIntent.HYBRID_QUERY):
            if self._retriever.property_names:
                candidates["Property.name"] = self._retriever.property_names

        sem_shape = self._retriever.sem_field_values.get("sem_shape")
        if sem_shape and intent.intent not in (QueryIntent.COUNT, QueryIntent.LIST):
            candidates["Element.sem_shape"] = sem_shape

        # Limit name samples to categories the question actually mentions to avoid
        # beam/column keywords bleeding into a wall query.
        sample_names = None
        structured_intents = (
            QueryIntent.MATERIAL_QUERY,
            QueryIntent.PROPERTY_FILTER,
            QueryIntent.HYBRID_QUERY,
        )
        if intent.intent in structured_intents and self._retriever.element_name_samples:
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
    def _build_context(intent: IntentResult, schema_context: str, semantic_context: str) -> str:
        reasons = "; ".join(intent.reasons)
        return (
            f"Database schema:\n{schema_context}\n\n"
            f"Semantic IFC dictionary:\n{semantic_context}\n\n"
            f"Detected intent: {intent.intent.value}\n"
            f"Confidence: {intent.confidence}\n"
            f"Reasons: {reasons}"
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
    import os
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
    # "How many walls are on each storey?",
    # "Which walls are external?",
    # "Which walls use concrete?",
    "哪些牆使用混凝土",
    # "What are the beam sizes?",
    # "Which walls are 15 cm thick?",
    # "哪些外牆是RC?",
    # "哪些梁是75x90?",
    ]

    for q in questions:
        result = engine.run(q)
        print(f"  Intent:  {result.intent.intent.value} (conf={result.intent.confidence})")
        print(f"  Cypher:  {result.cypher}")
        if result.error:
            print(f"  Error:   {result.error}")
        else:
            print(f"  Records: {len(result.records)} rows")
            for row in result.records[:3]:
                print(f"    {row}")

    driver.close()
