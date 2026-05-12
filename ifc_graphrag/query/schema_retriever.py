import json
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set

import neo4j
from neo4j import Driver

from ifc_graphrag.query.classifier import QueryIntent

_CACHE_TTL_SECONDS = 1800  # 30 minutes


class SchemaRetriever:
    """
    Fetches live Neo4j schema for the IFC graph.

    Difference from SchemaDictionary:
    - SchemaDictionary holds expected IFC semantic mappings (static).
    - SchemaRetriever checks what actually exists in the current database.
    """

    IGNORED_LABELS = {"GraphNode"}

    def __init__(
        self,
        driver: Driver,
        database: str = "neo4j",
        auto_load: bool = True,
        cache_path: Optional[Path] = None,
        cache_ttl: int = _CACHE_TTL_SECONDS,
    ):
        self.driver = driver
        self.database = database
        self._cache_path = cache_path or Path(".schema_cache.json")
        self._cache_ttl = cache_ttl

        self.labels: List[str] = []
        self.relationships: List[Tuple[str, str, str]] = []
        self.node_properties: Dict[str, List[str]] = {}
        self.property_names: List[str] = []
        self.property_full_names: List[str] = []
        self.quantity_names: List[str] = []
        self.quantity_full_names: List[str] = []
        self.material_names: List[str] = []
        self.element_name_samples: Dict[str, List[str]] = {}
        self.sem_fields: Dict[str, List[str]] = {}
        self.sem_field_values: Dict[str, List[str]] = {}

        if auto_load:
            self.refresh()

    def refresh(self, force: bool = False) -> None:
        """Reload schema from Neo4j, or from disk cache if still fresh. Pass force=True to bypass cache."""
        if not force and self._load_cache():
            return

        self.labels = self._fetch_labels()
        self.relationships = self._fetch_relationships()
        self.node_properties = self._fetch_node_properties()
        self.property_names = self._fetch_common_property_names()
        self.property_full_names = self._fetch_common_property_full_names()
        self.quantity_names = self._fetch_common_quantity_names()
        self.quantity_full_names = self._fetch_common_quantity_full_names()
        self.material_names = self._fetch_common_material_names()
        self.element_name_samples = self._fetch_element_name_samples()
        self.sem_fields = self._fetch_sem_fields()
        self.sem_field_values = self._fetch_sem_field_values()
        self._save_cache()

    def _load_cache(self) -> bool:
        try:
            if not self._cache_path.exists():
                return False
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
            if time.time() - data.get("cached_at", 0) > self._cache_ttl:
                return False
            self.labels = data["labels"]
            self.relationships = [tuple(r) for r in data["relationships"]]
            self.node_properties = data["node_properties"]
            self.property_names = data["property_names"]
            self.property_full_names = data["property_full_names"]
            self.quantity_names = data["quantity_names"]
            self.quantity_full_names = data["quantity_full_names"]
            self.material_names = data["material_names"]
            self.element_name_samples = data.get("element_name_samples", {})
            self.sem_fields = data.get("sem_fields", {})
            self.sem_field_values = data.get("sem_field_values", {})
            return True
        except Exception:
            return False

    def _save_cache(self) -> None:
        try:
            data = {
                "cached_at": time.time(),
                "labels": self.labels,
                "relationships": [list(r) for r in self.relationships],
                "node_properties": self.node_properties,
                "property_names": self.property_names,
                "property_full_names": self.property_full_names,
                "quantity_names": self.quantity_names,
                "quantity_full_names": self.quantity_full_names,
                "material_names": self.material_names,
                "element_name_samples": self.element_name_samples,
                "sem_fields": self.sem_fields,
                "sem_field_values": self.sem_field_values,
            }
            self._cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass

    @property
    def has_semantic_fields(self) -> bool:
        return bool(self.sem_fields)

    def get_element_name_samples(self, label: str, limit: int = 200) -> List[str]:
        query = f"""
        MATCH (e:{label})
        WHERE e.name IS NOT NULL
        RETURN DISTINCT e.name AS name
        ORDER BY name
        LIMIT $limit
        """
        with self.driver.session(database=self.database, notifications_min_severity=neo4j.NotificationMinimumSeverity.OFF) as session:
            result = session.run(query, limit=limit)
            return [row["name"] for row in result]

    _AUXILIARY_LABELS = {"Property", "Quantity", "Material", "Opening", "Element", "Storey"}

    def get_context(
        self,
        question: Optional[str] = None,
        intent=None,
        relevant_labels: Optional[Set[str]] = None,
    ) -> Dict[str, str]:
        return {
            "schema": self._build_schema_text(question, intent=intent, relevant_labels=relevant_labels),
        }

    def get_allowed_labels(self) -> Set[str]:
        return set(self.labels)

    def get_allowed_relationships(self) -> Set[str]:
        return {rel for _, rel, _ in self.relationships}

    def get_known_property_names(self) -> Set[str]:
        return set(self.property_names)

    def get_known_quantity_names(self) -> Set[str]:
        return set(self.quantity_names)

    def _build_schema_text(
        self,
        question: Optional[str] = None,
        intent=None,
        relevant_labels: Optional[Set[str]] = None,
    ) -> str:
        detail_intents = (None, QueryIntent.HYBRID_QUERY, QueryIntent.FUZZY_SEMANTIC_QUERY, QueryIntent.UNKNOWN)
        include_properties = intent in (*detail_intents, QueryIntent.PROPERTY_FILTER, QueryIntent.COUNT, QueryIntent.LIST)
        include_quantities = intent in (*detail_intents, QueryIntent.QUANTITY_QUERY)
        include_materials = intent in (*detail_intents, QueryIntent.MATERIAL_QUERY)

        if relevant_labels:
            effective_set = {l for l in self.labels if l in relevant_labels or l in self._AUXILIARY_LABELS}
        else:
            effective_set = set(self.labels)
        effective_labels = [l for l in self.labels if l in effective_set]

        relevant_property_names = (
            self._filter_relevant_values(self.property_names, question, fallback_limit=30)
            if include_properties else []
        )
        relevant_quantity_names = (
            self._filter_relevant_values(self.quantity_names, question, fallback_limit=30)
            if include_quantities else []
        )
        relevant_material_names = (
            self._filter_relevant_values(self.material_names, question, fallback_limit=30)
            if include_materials else []
        )

        lines: List[str] = ["Actual Neo4j IFC graph schema:"]

        lines.append("\nNode labels:")
        for label in effective_labels:
            lines.append(f"- {label}")

        if self.relationships:
            lines.append("\nExisting relationship patterns:")
            for start, rel, end in self.relationships:
                if start in effective_set or end in effective_set:
                    lines.append(f"- (:{start})-[:{rel}]->(:{end})")

        if self.node_properties:
            lines.append("\nNode properties by label:")
            for label, props in self.node_properties.items():
                if label not in effective_set or not props:
                    continue
                sem = sorted(p for p in props if p.startswith("sem_")
                             and not p.endswith(("_conf", "_src", "_conflict")))
                raw = sorted(p for p in props if not p.startswith("sem_"))
                lines.append(f"\n{label}:")
                if raw:
                    lines.append(f"  raw fields:  {raw}")
                if sem:
                    lines.append(f"  sem_* fields (use directly in WHERE — no graph traversal needed): {sem}")

        if relevant_property_names:
            lines.append("\nAvailable Property.name values:")
            for name in relevant_property_names:
                lines.append(f"- {name}")

        if relevant_quantity_names:
            lines.append("\nAvailable Quantity.name values:")
            for name in relevant_quantity_names:
                lines.append(f"- {name}")

        if relevant_material_names:
            lines.append("\nAvailable Material.name values (use these exact strings in Cypher, not English translations):")
            for name in relevant_material_names:
                lines.append(f"- {name}")

        if self.sem_fields:
            filtered_sem = {l: f for l, f in self.sem_fields.items() if l in effective_set}
            if filtered_sem:
                lines.append(
                    "\nSemantic enriched fields (sem_*) — inferred from IFC text at ingestion time,"
                    " more reliable than raw material/property nodes for messy IFC files:"
                )
                lines.append(
                    "  Use e.sem_<attr> directly in WHERE clauses instead of traversing HAS_MATERIAL / HAS_PROPERTY."
                )
                for label, fields in sorted(filtered_sem.items()):
                    lines.append(f"  {label}: {fields}")

        if self.sem_field_values:
            sem_vals: Dict[str, List[str]] = {}
            for field, values in self.sem_field_values.items():
                if "material" in field and include_materials:
                    sem_vals[field] = values
                elif "material" not in field and (include_properties or include_quantities):
                    sem_vals[field] = values
            if sem_vals:
                lines.append(
                    "\nSemantic field value vocabulary (use these exact values in WHERE e.sem_* IN [...] clauses):"
                )
                for field, values in sorted(sem_vals.items()):
                    lines.append(f"  {field}: {values}")

        lines.append(
            "Query conventions:\n"
            "- Use (:ElementLabel)-[:HAS_PROPERTY]->(:Property) for IFC properties.\n"
            "- Use Property.name or Property.full_name to identify the property.\n"
            "- Use Property.value for the property value.\n"
            "- Use (:ElementLabel)-[:HAS_QUANTITY]->(:Quantity) for IFC quantities.\n"
            "- Use Quantity.name or Quantity.full_name to identify the quantity.\n"
            "- Use Quantity.value for the numeric quantity value.\n"
            "- Use (:ElementLabel)-[:HAS_MATERIAL]->(:Material) for materials.\n"
            "- Use Material.name for material matching.\n"
            "- Use (:Storey)-[:CONTAINS]->(:ElementLabel) for storey/floor containment."
        )

        return "\n".join(lines)

    def _filter_relevant_values(
        self,
        values: List[str],
        question: Optional[str],
        fallback_limit: int = 50,
    ) -> List[str]:
        if not question:
            return values[:fallback_limit]

        question_lower = question.lower()
        relevant = []
        others = []

        for value in values:
            value_str = str(value)
            value_lower = value_str.lower()
            compact_value = value_lower.replace("_", "").replace(" ", "")
            compact_question = question_lower.replace("_", "").replace(" ", "")

            if (
                value_lower in question_lower
                or compact_value in compact_question
                or any(part in question_lower for part in value_lower.split())
            ):
                relevant.append(value_str)
            else:
                others.append(value_str)

        return relevant + others[: max(0, fallback_limit - len(relevant))]

    def _fetch_labels(self) -> List[str]:
        query = "CALL db.labels() YIELD label RETURN label ORDER BY label"
        with self.driver.session(database=self.database, notifications_min_severity=neo4j.NotificationMinimumSeverity.OFF) as session:
            result = session.run(query)
            return [row["label"] for row in result if row["label"] not in self.IGNORED_LABELS]

    def _fetch_relationships(self) -> List[Tuple[str, str, str]]:
        query = """
        MATCH (a)-[r]->(b)
        WITH [l IN labels(a) WHERE l <> 'GraphNode' AND l <> 'Element'][0] AS specificStart,
             [l IN labels(a) WHERE l <> 'GraphNode'][0] AS genericStart,
             type(r) AS relType,
             [l IN labels(b) WHERE l <> 'GraphNode' AND l <> 'Element'][0] AS specificEnd,
             [l IN labels(b) WHERE l <> 'GraphNode'][0] AS genericEnd
        WITH coalesce(specificStart, genericStart) AS startLabel,
             relType,
             coalesce(specificEnd, genericEnd) AS endLabel
        WHERE startLabel IS NOT NULL AND endLabel IS NOT NULL
        RETURN DISTINCT startLabel, relType, endLabel
        ORDER BY startLabel, relType, endLabel
        LIMIT 300
        """
        with self.driver.session(database=self.database, notifications_min_severity=neo4j.NotificationMinimumSeverity.OFF) as session:
            result = session.run(query)
            return [(row["startLabel"], row["relType"], row["endLabel"]) for row in result]

    def _fetch_node_properties(self) -> Dict[str, List[str]]:
        query = """
        CALL db.schema.nodeTypeProperties()
        YIELD nodeLabels, propertyName
        WHERE propertyName IS NOT NULL
        WITH coalesce(
               [l IN nodeLabels WHERE l <> 'GraphNode' AND l <> 'Element'][0],
               [l IN nodeLabels WHERE l <> 'GraphNode'][0]
             ) AS label, propertyName
        WHERE label IS NOT NULL
        RETURN DISTINCT label, propertyName
        ORDER BY label, propertyName
        """
        props: Dict[str, List[str]] = {}
        with self.driver.session(database=self.database, notifications_min_severity=neo4j.NotificationMinimumSeverity.OFF) as session:
            for row in session.run(query):
                props.setdefault(row["label"], []).append(row["propertyName"])
        return props

    def _fetch_common_property_names(self, limit: int = 200) -> List[str]:
        with self.driver.session(database=self.database, notifications_min_severity=neo4j.NotificationMinimumSeverity.OFF) as session:
            result = session.run("MATCH (p:Property) WHERE p.name IS NOT NULL RETURN DISTINCT p.name AS name ORDER BY name LIMIT $limit", limit=limit)
            return [row["name"] for row in result]

    def _fetch_common_property_full_names(self, limit: int = 100) -> List[str]:
        with self.driver.session(database=self.database, notifications_min_severity=neo4j.NotificationMinimumSeverity.OFF) as session:
            result = session.run("MATCH (p:Property) WHERE p.full_name IS NOT NULL RETURN DISTINCT p.full_name AS full_name ORDER BY full_name LIMIT $limit", limit=limit)
            return [row["full_name"] for row in result]

    def _fetch_common_quantity_names(self, limit: int = 200) -> List[str]:
        with self.driver.session(database=self.database, notifications_min_severity=neo4j.NotificationMinimumSeverity.OFF) as session:
            result = session.run("MATCH (q:Quantity) WHERE q.name IS NOT NULL RETURN DISTINCT q.name AS name ORDER BY name LIMIT $limit", limit=limit)
            return [row["name"] for row in result]

    def _fetch_common_quantity_full_names(self, limit: int = 100) -> List[str]:
        with self.driver.session(database=self.database, notifications_min_severity=neo4j.NotificationMinimumSeverity.OFF) as session:
            result = session.run("MATCH (q:Quantity) WHERE q.full_name IS NOT NULL RETURN DISTINCT q.full_name AS full_name ORDER BY full_name LIMIT $limit", limit=limit)
            return [row["full_name"] for row in result]

    def _fetch_element_name_samples(self, samples_per_category: int = 5) -> Dict[str, List[str]]:
        query = """
        MATCH (e:Element)
        WHERE e.name IS NOT NULL AND e.category IS NOT NULL
        WITH e.category AS category, collect(DISTINCT e.name)[..$limit] AS samples
        RETURN category, samples
        ORDER BY category
        """
        with self.driver.session(database=self.database, notifications_min_severity=neo4j.NotificationMinimumSeverity.OFF) as session:
            result = session.run(query, limit=samples_per_category)
            return {row["category"]: row["samples"] for row in result}

    def _fetch_sem_fields(self) -> Dict[str, List[str]]:
        query = """
        CALL db.schema.nodeTypeProperties()
        YIELD nodeLabels, propertyName
        WHERE propertyName STARTS WITH 'sem_'
          AND NOT propertyName ENDS WITH '_conf'
          AND NOT propertyName ENDS WITH '_src'
          AND NOT propertyName ENDS WITH '_conflict'
        WITH [l IN nodeLabels WHERE l <> 'GraphNode' AND l <> 'Element'][0] AS label,
             propertyName
        WHERE label IS NOT NULL
        RETURN DISTINCT label, propertyName
        ORDER BY label, propertyName
        """
        result: Dict[str, List[str]] = {}
        with self.driver.session(database=self.database, notifications_min_severity=neo4j.NotificationMinimumSeverity.OFF) as session:
            for row in session.run(query):
                result.setdefault(row["label"], []).append(row["propertyName"])
        return result

    def _fetch_sem_field_values(self, limit: int = 50) -> Dict[str, List[str]]:
        import re as _re
        categorical_fields = ["sem_material", "sem_shape", "sem_reference_type"]
        result: Dict[str, List[str]] = {}
        with self.driver.session(database=self.database, notifications_min_severity=neo4j.NotificationMinimumSeverity.OFF) as session:
            for field in categorical_fields:
                if not _re.match(r"^sem_[a-z_]+$", field):
                    continue
                query = f"""
                MATCH (e:Element)
                WHERE e.{field} IS NOT NULL
                RETURN DISTINCT e.{field} AS value
                ORDER BY value
                LIMIT $limit
                """
                try:
                    rows = session.run(query, limit=limit)
                    values = [str(row["value"]) for row in rows if row["value"] is not None]
                    if values:
                        result[field] = values
                except Exception:
                    pass
        return result

    def _fetch_common_material_names(self, limit: int = 100) -> List[str]:
        with self.driver.session(database=self.database, notifications_min_severity=neo4j.NotificationMinimumSeverity.OFF) as session:
            result = session.run("MATCH (m:Material) WHERE m.name IS NOT NULL RETURN DISTINCT m.name AS name ORDER BY name LIMIT $limit", limit=limit)
            return [row["name"] for row in result]


if __name__ == "__main__":
    from neo4j import GraphDatabase
    from ifc_graphrag.config import Config

    cfg = Config.from_env()
    driver = GraphDatabase.driver(cfg.neo4j_uri, auth=(cfg.neo4j_user, cfg.neo4j_password))

    retriever = SchemaRetriever(driver)
    context = retriever.get_context(question="Which external walls use concrete?")
    print(context["schema"])

    driver.close()
