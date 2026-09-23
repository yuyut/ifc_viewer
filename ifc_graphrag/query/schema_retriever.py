import json
import time
from dataclasses import dataclass, field, fields as dataclass_fields
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set

import neo4j
from neo4j import Driver

from ifc_graphrag.query.classifier import QueryIntent

_CACHE_TTL_SECONDS = 1800
_SEM_CATEGORICAL_FIELDS = ("sem_material", "sem_shape", "sem_reference_type")
_IGNORED_LABELS = frozenset({"GraphNode", "Archived"})
_AUXILIARY_LABELS = frozenset({"Property", "Quantity", "Material", "Opening", "Element", "Storey"})

_QUERY_CONVENTIONS = (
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


def schema_cache_path(database: str) -> Path:
    """Per-database schema cache file, e.g. .schema_cache.c4-ifc.json."""
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in database)
    return Path(f".schema_cache.{safe}.json")


@dataclass
class SchemaSnapshot:
    """All schema data fetched from the live graph, used for prompt context and caching."""

    labels: List[str] = field(default_factory=list)
    relationships: List[Tuple[str, str, str]] = field(default_factory=list)
    node_properties: Dict[str, List[str]] = field(default_factory=dict)
    property_names: List[str] = field(default_factory=list)
    property_full_names: List[str] = field(default_factory=list)
    quantity_names: List[str] = field(default_factory=list)
    quantity_full_names: List[str] = field(default_factory=list)
    material_names: List[str] = field(default_factory=list)
    storey_names: List[str] = field(default_factory=list)
    element_name_samples: Dict[str, List[str]] = field(default_factory=dict)
    element_type_inventory: Dict[str, Dict] = field(default_factory=dict)
    sem_fields: Dict[str, List[str]] = field(default_factory=dict)
    sem_field_values: Dict[str, List[str]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in dataclass_fields(self)}
        d["relationships"] = [list(r) for r in self.relationships]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SchemaSnapshot":
        known = {f.name for f in dataclass_fields(cls)}
        values = {k: v for k, v in d.items() if k in known}
        values["relationships"] = [tuple(r) for r in values.get("relationships", [])]
        return cls(**values)


class SchemaRetriever:
    """
    Fetches live Neo4j schema for the IFC graph.

    SchemaDictionary holds static IFC semantic mappings.
    SchemaRetriever checks what actually exists in the current database.
    """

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
        # One cache file per database: a shared file let one database's
        # schema (e.g. sem_* fields) leak into prompts for another.
        self._cache_path = cache_path or schema_cache_path(database)
        self._cache_ttl = cache_ttl
        self._snap = SchemaSnapshot()

        if auto_load:
            self.refresh()

    def __getattr__(self, name: str):
        snap = self.__dict__.get("_snap")
        if snap is not None and hasattr(snap, name):
            return getattr(snap, name)
        raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")

    @property
    def has_semantic_fields(self) -> bool:
        return bool(self._snap.sem_fields)

    # ── Public API ────────────────────────────────────────────────────────────

    def refresh(self, force: bool = False) -> None:
        """Reload schema from Neo4j, or from disk cache if still fresh."""
        if not force and self._load_cache():
            return
        self._fetch_all()
        self._save_cache()

    def get_context(
        self,
        question: Optional[str] = None,
        intent=None,
        relevant_labels: Optional[Set[str]] = None,
    ) -> Dict[str, str]:
        return {"schema": self._build_schema_text(question, intent=intent, relevant_labels=relevant_labels)}

    def get_allowed_labels(self) -> Set[str]:
        return set(self._snap.labels)

    def get_allowed_relationships(self) -> Set[str]:
        return {rel for _, rel, _ in self._snap.relationships}

    def get_known_property_names(self) -> Set[str]:
        return set(self._snap.property_names)

    def get_known_quantity_names(self) -> Set[str]:
        return set(self._snap.quantity_names)

    def get_element_name_samples(self, label: str, limit: int = 200) -> List[str]:
        query = f"""
        MATCH (e:{label})
        WHERE e.name IS NOT NULL
        RETURN DISTINCT e.name AS name
        ORDER BY name
        LIMIT $limit
        """
        with self._session() as session:
            return [row["name"] for row in session.run(query, limit=limit)]

    # ── Cache ─────────────────────────────────────────────────────────────────

    def _load_cache(self) -> bool:
        try:
            if not self._cache_path.exists():
                return False
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
            if data.get("database") != self.database:
                return False
            if time.time() - data.get("cached_at", 0) > self._cache_ttl:
                return False
            self._snap = SchemaSnapshot.from_dict(data)
            return True
        except Exception:
            return False

    def _save_cache(self) -> None:
        try:
            data = {"cached_at": time.time(), "database": self.database, **self._snap.to_dict()}
            self._cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass

    # ── Schema text ───────────────────────────────────────────────────────────

    def _build_schema_text(
        self,
        question: Optional[str] = None,
        intent=None,
        relevant_labels: Optional[Set[str]] = None,
    ) -> str:
        detail_intents = (None, QueryIntent.HYBRID_QUERY, QueryIntent.FUZZY_SEMANTIC_QUERY, QueryIntent.UNKNOWN)
        inc_props = intent in (*detail_intents, QueryIntent.PROPERTY_FILTER, QueryIntent.COUNT, QueryIntent.LIST)
        inc_qty = intent in (*detail_intents, QueryIntent.QUANTITY_QUERY)
        inc_mat = intent in (*detail_intents, QueryIntent.MATERIAL_QUERY)

        effective_set = (
            {l for l in self._snap.labels if l in relevant_labels or l in _AUXILIARY_LABELS}
            if relevant_labels else set(self._snap.labels)
        )
        effective_labels = [l for l in self._snap.labels if l in effective_set]

        sections = [
            "Actual Neo4j IFC graph schema:",
            self._section_inventory(),
            self._section_labels(effective_labels),
            self._section_relationships(effective_set),
            self._section_node_properties(effective_set),
            self._section_value_lists(question, inc_props, inc_qty, inc_mat),
            self._section_sem_fields(effective_set, inc_props, inc_qty, inc_mat),
            _QUERY_CONVENTIONS,
        ]
        return "\n".join(s for s in sections if s)

    def _section_inventory(self) -> str:
        if not self._snap.element_type_inventory:
            return ""
        lines = [
            "\nElement types present in this model"
            " (use ONLY these exact labels in Cypher — do not invent others):"
        ]
        for ifc_type, info in self._snap.element_type_inventory.items():
            samples = info.get("samples", [])
            sample_note = f" — e.g. {', '.join(repr(s) for s in samples[:3])}" if samples else ""
            lines.append(f"- {ifc_type}: {info['count']} elements{sample_note}")
        return "\n".join(lines)

    def _section_labels(self, effective_labels: List[str]) -> str:
        lines = ["\nNode labels:"]
        lines.extend(f"- {l}" for l in effective_labels)
        return "\n".join(lines)

    def _section_relationships(self, effective_set: Set[str]) -> str:
        rels = [
            f"- (:{s})-[:{r}]->(:{e})"
            for s, r, e in self._snap.relationships
            if s in effective_set or e in effective_set
        ]
        if not rels:
            return ""
        return "\n".join(["\nExisting relationship patterns:"] + rels)

    def _section_node_properties(self, effective_set: Set[str]) -> str:
        blocks: List[str] = []
        for label, props in self._snap.node_properties.items():
            if label not in effective_set or not props:
                continue
            sem = sorted(p for p in props if p.startswith("sem_") and not p.endswith(("_conf", "_src", "_conflict")))
            raw = sorted(p for p in props if not p.startswith("sem_"))
            if not raw and not sem:
                continue
            blocks.append(f"\n{label}:")
            if raw:
                blocks.append(f"  raw fields:  {raw}")
            if sem:
                blocks.append(f"  sem_* fields (use directly in WHERE — no graph traversal needed): {sem}")
        if not blocks:
            return ""
        return "\n".join(["\nNode properties by label:"] + blocks)

    def _section_value_lists(
        self,
        question: Optional[str],
        inc_props: bool,
        inc_qty: bool,
        inc_mat: bool,
    ) -> str:
        lines: List[str] = []
        if inc_props and self._snap.property_names:
            lines.append("\nAvailable Property.name values:")
            lines.extend(f"- {n}" for n in self._filter_relevant(self._snap.property_names, question, 30))
        if inc_qty and self._snap.quantity_names:
            lines.append("\nAvailable Quantity.name values:")
            lines.extend(f"- {n}" for n in self._filter_relevant(self._snap.quantity_names, question, 30))
        if inc_mat and self._snap.material_names:
            lines.append("\nAvailable Material.name values (use these exact strings in Cypher, not English translations):")
            lines.extend(f"- {n}" for n in self._filter_relevant(self._snap.material_names, question, 30))
        return "\n".join(lines)

    def _section_sem_fields(
        self,
        effective_set: Set[str],
        inc_props: bool,
        inc_qty: bool,
        inc_mat: bool,
    ) -> str:
        lines: List[str] = []

        filtered_sem = {l: f for l, f in self._snap.sem_fields.items() if l in effective_set}
        if filtered_sem:
            lines += [
                "\nSemantic enriched fields (sem_*) — inferred from IFC text at ingestion time,"
                " more reliable than raw material/property nodes for messy IFC files:",
                "  Use e.sem_<attr> directly in WHERE clauses instead of traversing HAS_MATERIAL / HAS_PROPERTY.",
            ]
            lines.extend(f"  {label}: {flds}" for label, flds in sorted(filtered_sem.items()))

        sem_vals = {
            fld: vals
            for fld, vals in self._snap.sem_field_values.items()
            if ("material" in fld and inc_mat) or ("material" not in fld and (inc_props or inc_qty))
        }
        if sem_vals:
            lines.append("\nSemantic field value vocabulary (use these exact values in WHERE e.sem_* IN [...] clauses):")
            lines.extend(f"  {fld}: {vals}" for fld, vals in sorted(sem_vals.items()))

        return "\n".join(lines)

    # ── Fetch ─────────────────────────────────────────────────────────────────

    def _session(self):
        return self.driver.session(
            database=self.database,
            notifications_min_severity=neo4j.NotificationMinimumSeverity.OFF,
        )

    def _fetch_all(self) -> None:
        """Run all schema queries in a single session."""
        with self._session() as session:
            self._snap.labels = self._fetch_labels(session)
            self._snap.relationships = self._fetch_relationships(session)
            self._snap.node_properties, self._snap.sem_fields = self._fetch_properties_and_sem(session)
            self._snap.property_names = self._fetch_names(session, "Property", "name", 200)
            self._snap.property_full_names = self._fetch_names(session, "Property", "full_name", 100)
            self._snap.quantity_names = self._fetch_names(session, "Quantity", "name", 200)
            self._snap.quantity_full_names = self._fetch_names(session, "Quantity", "full_name", 100)
            self._snap.material_names = self._fetch_names(session, "Material", "name", 100)
            self._snap.storey_names = self._fetch_names(session, "Storey", "name", 100)
            self._snap.element_name_samples = self._fetch_element_name_samples(session)
            self._snap.element_type_inventory = self._fetch_element_type_inventory(session)
            self._snap.sem_field_values = self._fetch_sem_field_values(session)

    def _fetch_labels(self, session) -> List[str]:
        result = session.run("CALL db.labels() YIELD label RETURN label ORDER BY label")
        return [row["label"] for row in result if row["label"] not in _IGNORED_LABELS]

    def _fetch_relationships(self, session) -> List[Tuple[str, str, str]]:
        query = """
        MATCH (a)-[r]->(b)
        WHERE NOT a:Archived AND NOT b:Archived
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
        result = session.run(query)
        return [(row["startLabel"], row["relType"], row["endLabel"]) for row in result]

    def _fetch_properties_and_sem(
        self, session
    ) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
        """Single CALL that returns both raw node properties and sem_* fields."""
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
        node_props: Dict[str, List[str]] = {}
        sem_fields: Dict[str, List[str]] = {}
        for row in session.run(query):
            label, prop = row["label"], row["propertyName"]
            node_props.setdefault(label, []).append(prop)
            if prop.startswith("sem_") and not prop.endswith(("_conf", "_src", "_conflict")):
                sem_fields.setdefault(label, []).append(prop)
        return node_props, sem_fields

    def _fetch_names(self, session, label: str, prop: str, limit: int) -> List[str]:
        query = (
            f"MATCH (n:{label}) WHERE n.{prop} IS NOT NULL "
            f"RETURN DISTINCT n.{prop} AS v ORDER BY v LIMIT $limit"
        )
        return [row["v"] for row in session.run(query, limit=limit)]

    def _fetch_element_name_samples(self, session, samples_per_category: int = 5) -> Dict[str, List[str]]:
        query = """
        MATCH (e:Element)
        WHERE e.name IS NOT NULL AND e.category IS NOT NULL
        WITH e.category AS category, collect(DISTINCT e.name)[..$limit] AS samples
        RETURN category, samples
        ORDER BY category
        """
        result = session.run(query, limit=samples_per_category)
        return {row["category"]: row["samples"] for row in result}

    def _fetch_element_type_inventory(self, session, samples_per_type: int = 5) -> Dict[str, Dict]:
        query = """
        MATCH (e:Element)
        WITH [l IN labels(e) WHERE l <> 'Element' AND l <> 'GraphNode'][0] AS ifc_type,
             e.name AS name
        WHERE ifc_type IS NOT NULL
        WITH ifc_type, count(*) AS cnt, collect(DISTINCT name)[..$limit] AS samples
        RETURN ifc_type, cnt, samples
        ORDER BY cnt DESC
        """
        result = session.run(query, limit=samples_per_type)
        return {
            row["ifc_type"]: {"count": row["cnt"], "samples": row["samples"]}
            for row in result
        }

    def _fetch_sem_field_values(self, session, limit: int = 50) -> Dict[str, List[str]]:
        result: Dict[str, List[str]] = {}
        for fld in _SEM_CATEGORICAL_FIELDS:
            query = (
                f"MATCH (e:Element) WHERE e.{fld} IS NOT NULL "
                f"RETURN DISTINCT e.{fld} AS value ORDER BY value LIMIT $limit"
            )
            try:
                values = [str(row["value"]) for row in session.run(query, limit=limit) if row["value"] is not None]
                if values:
                    result[fld] = values
            except Exception:
                pass
        return result

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _filter_relevant(self, values: List[str], question: Optional[str], limit: int = 50) -> List[str]:
        if not question:
            return values[:limit]
        q = question.lower()
        cq = q.replace("_", "").replace(" ", "")
        relevant, others = [], []
        for v in values:
            vl = str(v).lower()
            cv = vl.replace("_", "").replace(" ", "")
            if vl in q or cv in cq or any(part in q for part in vl.split()):
                relevant.append(str(v))
            else:
                others.append(str(v))
        return relevant + others[: max(0, limit - len(relevant))]


if __name__ == "__main__":
    from neo4j import GraphDatabase
    from ifc_graphrag.config import Config

    cfg = Config.from_env()
    driver = GraphDatabase.driver(cfg.neo4j_uri, auth=(cfg.neo4j_user, cfg.neo4j_password))

    retriever = SchemaRetriever(driver)
    context = retriever.get_context(question="Which external walls use concrete?")
    print(context["schema"])

    driver.close()
