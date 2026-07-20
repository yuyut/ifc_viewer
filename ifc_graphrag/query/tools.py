from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import neo4j
from neo4j import Driver

from ifc_graphrag.constants import ELEMENT_LABELS, RELATIONSHIP_TYPES
from ifc_graphrag.ingestion.loader import validate_cypher_name

# excludes "Storey"/"Material"/"Property"/"Quantity" — find_elements
# matches building elements, not the graph's other node kinds.
_ELEMENT_MATCH_LABELS = frozenset(ELEMENT_LABELS | {"Element"})

# Element-to-element connectivity relationships — the default set
# get_relationship_paths traverses when the caller doesn't narrow it down.
# Excludes HAS_MATERIAL/HAS_PROPERTY/HAS_QUANTITY (that's get_element's job)
# and CONTAINS (spatial containment, already on storey_name).
_CONNECTIVITY_RELATIONSHIP_TYPES = frozenset({
    "CONNECTED_TO", "HAS_OPENING", "FILLS_OPENING", "BOUNDED_BY",
})


@dataclass
class ElementFilters:
    element_type: Optional[str] = None
    storey_name: Optional[str] = None
    is_external: Optional[bool] = None
    load_bearing: Optional[bool] = None
    material_values: Optional[List[str]] = None
    name_contains: Optional[List[str]] = None
    limit: int = 50

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class ElementRecord:
    global_id: Optional[str]
    ifc_type: Optional[str]
    category: Optional[str]
    name: Optional[str]
    storey_name: Optional[str]
    project_id: Optional[str]
    model_version: Optional[str]
    source_file: Optional[str]

    @classmethod
    def from_row(cls, row: Dict[str, Any]) -> "ElementRecord":
        return cls(
            global_id=row.get("global_id"),
            ifc_type=row.get("ifc_type"),
            category=row.get("category"),
            name=row.get("name"),
            storey_name=row.get("storey_name"),
            project_id=row.get("project_id"),
            model_version=row.get("model_version"),
            source_file=row.get("source_file"),
        )

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FindElementsResult:
    count: int
    truncated: bool
    elements: List[ElementRecord]
    filters_applied: dict
    cypher: str
    params: dict

    def to_dict(self) -> dict:
        return {
            "count": self.count,
            "truncated": self.truncated,
            "elements": [e.to_dict() for e in self.elements],
            "filters_applied": self.filters_applied,
            "cypher": self.cypher,
            "params": self.params,
        }


@dataclass
class PropertyValue:
    pset: Optional[str]
    name: Optional[str]
    full_name: Optional[str]
    value: Any

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class QuantityValue:
    qset: Optional[str]
    name: Optional[str]
    full_name: Optional[str]
    value: Any
    unit: Optional[str]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MaterialRef:
    name: Optional[str]
    type: Optional[str]
    assignment_type: Optional[str]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ElementDetail:
    global_id: str
    ifc_type: Optional[str]
    category: Optional[str]
    name: Optional[str]
    storey_name: Optional[str]
    project_id: Optional[str]
    model_version: Optional[str]
    source_file: Optional[str]
    imported_at: Optional[str]
    sem_fields: Dict[str, Any]
    materials: List[MaterialRef]
    properties: List[PropertyValue]
    quantities: List[QuantityValue]

    def to_dict(self) -> dict:
        return {
            "global_id": self.global_id,
            "ifc_type": self.ifc_type,
            "category": self.category,
            "name": self.name,
            "storey_name": self.storey_name,
            "project_id": self.project_id,
            "model_version": self.model_version,
            "source_file": self.source_file,
            "imported_at": self.imported_at,
            "sem_fields": self.sem_fields,
            "materials": [m.to_dict() for m in self.materials],
            "properties": [p.to_dict() for p in self.properties],
            "quantities": [q.to_dict() for q in self.quantities],
        }


@dataclass
class RelatedElement:
    global_id: Optional[str]
    ifc_type: Optional[str]
    category: Optional[str]
    name: Optional[str]
    relationship_type: str
    direction: str  # "outgoing" | "incoming"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RelationshipPathsResult:
    global_id: str
    related: List[RelatedElement]

    def to_dict(self) -> dict:
        return {
            "global_id": self.global_id,
            "related": [r.to_dict() for r in self.related],
        }


@dataclass
class ModelSummary:
    project_id: str
    model_version: str
    discipline: Optional[str]
    source_file: Optional[str]
    imported_at: Optional[str]
    element_count: int
    storey_count: int
    counts_by_category: Dict[str, int]
    counts_by_storey: Dict[str, int]

    def to_dict(self) -> dict:
        return asdict(self)


def _session(driver: Driver, database: str):
    return driver.session(
        database=database,
        notifications_min_severity=neo4j.NotificationMinimumSeverity.OFF,
    )


def _version_clause(
    alias: str, project_id: str, model_version: Optional[str]
) -> Tuple[str, Dict[str, Any]]:
    """
    Shared version-resolution rule for find_elements/get_model_summary:
    an explicit model_version pins a specific revision; omitting it means
    "whatever is current for this project" (is_current is maintained by
    Neo4jLoader.archive_stale_versions at ingest time).
    """
    if model_version:
        return (
            f"{alias}.project_id = $project_id AND {alias}.model_version = $model_version",
            {"project_id": project_id, "model_version": model_version},
        )
    return (
        f"{alias}.project_id = $project_id AND {alias}.is_current = true",
        {"project_id": project_id},
    )


def _resolve_node_id(
    session, project_id: str, global_id: str, model_version: Optional[str]
) -> Optional[str]:
    """Looks up the composite (project/version-scoped) node id for a GlobalId."""
    where_clause, params = _version_clause("e", project_id, model_version)
    params["global_id"] = global_id
    row = session.run(
        f"MATCH (e:Element) WHERE e.global_id = $global_id AND {where_clause} "
        "RETURN e.id AS id LIMIT 1",
        **params,
    ).single()
    return row["id"] if row else None


def _build_element_where(
    project_id: str, filters: ElementFilters, model_version: Optional[str]
) -> Tuple[str, str, Dict[str, Any]]:
    """Shared label + WHERE-clause construction for find_elements/count_elements."""
    label = validate_cypher_name(
        filters.element_type or "Element", _ELEMENT_MATCH_LABELS, "element_type"
    )

    where_clause, params = _version_clause("e", project_id, model_version)
    where_parts = [where_clause]

    if filters.storey_name:
        where_parts.append("e.storey_name = $storey_name")
        params["storey_name"] = filters.storey_name

    if filters.is_external is not None:
        where_parts.append(
            "(e.sem_is_external = $is_external OR EXISTS { "
            "(e)-[:HAS_PROPERTY]->(p_ext:Property) "
            "WHERE toLower(p_ext.name) = 'isexternal' "
            "AND toLower(toString(p_ext.value)) = toLower(toString($is_external)) })"
        )
        params["is_external"] = filters.is_external

    if filters.load_bearing is not None:
        where_parts.append(
            "(e.sem_is_load_bearing = $load_bearing OR EXISTS { "
            "(e)-[:HAS_PROPERTY]->(p_lb:Property) "
            "WHERE toLower(p_lb.name) = 'loadbearing' "
            "AND toLower(toString(p_lb.value)) = toLower(toString($load_bearing)) })"
        )
        params["load_bearing"] = filters.load_bearing

    if filters.material_values:
        where_parts.append(
            "(e.sem_material IN $material_values OR EXISTS { "
            "(e)-[:HAS_MATERIAL]->(m:Material) WHERE m.name IN $material_values })"
        )
        params["material_values"] = filters.material_values

    if filters.name_contains:
        where_parts.append(
            "ANY(kw IN $name_keywords WHERE toLower(e.name) CONTAINS toLower(kw))"
        )
        params["name_keywords"] = filters.name_contains

    return label, " AND ".join(where_parts), params


def find_elements(
    driver: Driver,
    database: str,
    project_id: str,
    filters: Optional[ElementFilters] = None,
    model_version: Optional[str] = None,
) -> FindElementsResult:
    """
    Deterministic, parameterized element lookup — the fixed-template
    alternative to LLM-generated Cypher for filter-shaped questions
    (list/property/material/storey). Only the element label is
    string-interpolated, and only after allowlist validation; every
    filter value travels as a bound parameter.

    Results are capped at filters.limit — for an exact total count use
    count_elements instead, which isn't subject to truncation.
    """
    filters = filters or ElementFilters()
    label, where_text, params = _build_element_where(project_id, filters, model_version)

    limit = max(1, filters.limit)
    params["limit"] = limit + 1

    cypher = (
        f"MATCH (e:{label}) WHERE {where_text} "
        "RETURN e.global_id AS global_id, e.ifc_type AS ifc_type, e.category AS category, "
        "e.name AS name, e.storey_name AS storey_name, e.project_id AS project_id, "
        "e.model_version AS model_version, e.source_file AS source_file "
        "ORDER BY e.name LIMIT $limit"
    )

    with _session(driver, database) as session:
        rows = session.run(cypher, **params).data()

    truncated = len(rows) > limit
    rows = rows[:limit]

    return FindElementsResult(
        count=len(rows),
        truncated=truncated,
        elements=[ElementRecord.from_row(r) for r in rows],
        filters_applied=filters.to_dict(),
        cypher=cypher,
        params=params,
    )


def count_elements(
    driver: Driver,
    database: str,
    project_id: str,
    filters: Optional[ElementFilters] = None,
    model_version: Optional[str] = None,
) -> Tuple[int, str]:
    """
    Exact count of elements matching filters (ignores filters.limit) —
    use this instead of find_elements().count when the question is
    "how many", since find_elements' count is capped/truncated at its limit.
    Returns (count, cypher_executed).
    """
    filters = filters or ElementFilters()
    label, where_text, params = _build_element_where(project_id, filters, model_version)

    cypher = f"MATCH (e:{label}) WHERE {where_text} RETURN count(e) AS n"

    with _session(driver, database) as session:
        n = session.run(cypher, **params).single()["n"]

    return n, cypher


def get_model_summary(
    driver: Driver,
    database: str,
    project_id: str,
    model_version: Optional[str] = None,
) -> ModelSummary:
    """Project/version rollup: element counts by category and by storey."""
    where_clause, params = _version_clause("n", project_id, model_version)

    with _session(driver, database) as session:
        meta_row = session.run(
            f"MATCH (n:GraphNode) WHERE {where_clause} "
            "RETURN n.project_id AS project_id, n.model_version AS model_version, "
            "n.discipline AS discipline, n.source_file AS source_file, "
            "n.imported_at AS imported_at LIMIT 1",
            **params,
        ).single()

        if meta_row is None:
            version_desc = model_version or "current"
            raise ValueError(f"No model found for project_id={project_id!r} ({version_desc}).")

        resolved_version = meta_row["model_version"]
        elem_params = {"project_id": project_id, "model_version": resolved_version}

        category_rows = session.run(
            "MATCH (e:Element {project_id: $project_id, model_version: $model_version}) "
            "RETURN e.category AS category, count(*) AS n",
            **elem_params,
        ).data()

        storey_rows = session.run(
            "MATCH (e:Element {project_id: $project_id, model_version: $model_version}) "
            "WHERE e.storey_name IS NOT NULL "
            "RETURN e.storey_name AS storey, count(*) AS n",
            **elem_params,
        ).data()

        storey_count = session.run(
            "MATCH (s:Storey {project_id: $project_id, model_version: $model_version}) "
            "RETURN count(s) AS n",
            **elem_params,
        ).single()["n"]

    counts_by_category = {r["category"]: r["n"] for r in category_rows}
    counts_by_storey = {r["storey"]: r["n"] for r in storey_rows}

    return ModelSummary(
        project_id=meta_row["project_id"],
        model_version=resolved_version,
        discipline=meta_row["discipline"],
        source_file=meta_row["source_file"],
        imported_at=meta_row["imported_at"],
        element_count=sum(counts_by_category.values()),
        storey_count=storey_count,
        counts_by_category=counts_by_category,
        counts_by_storey=counts_by_storey,
    )


def get_element(
    driver: Driver,
    database: str,
    project_id: str,
    global_id: str,
    model_version: Optional[str] = None,
) -> Optional[ElementDetail]:
    """Full detail on one element by GlobalId — materials, properties, quantities,
    and sem_* fields. Returns None if no such element exists (a normal, expected
    outcome here — unlike get_model_summary's "no model" case, this isn't a setup error)."""
    with _session(driver, database) as session:
        node_id = _resolve_node_id(session, project_id, global_id, model_version)
        if node_id is None:
            return None

        node_row = session.run(
            "MATCH (e:GraphNode {id: $id}) RETURN e AS e", id=node_id
        ).single()
        props = dict(node_row["e"])

        materials = session.run(
            "MATCH (e:GraphNode {id: $id})-[r:HAS_MATERIAL]->(m:Material) "
            "RETURN m.name AS name, m.type AS type, r.assignment_type AS assignment_type",
            id=node_id,
        ).data()
        properties = session.run(
            "MATCH (e:GraphNode {id: $id})-[:HAS_PROPERTY]->(p:Property) "
            "RETURN p.pset AS pset, p.name AS name, p.full_name AS full_name, p.value AS value",
            id=node_id,
        ).data()
        quantities = session.run(
            "MATCH (e:GraphNode {id: $id})-[:HAS_QUANTITY]->(q:Quantity) "
            "RETURN q.qset AS qset, q.name AS name, q.full_name AS full_name, "
            "q.value AS value, q.unit AS unit",
            id=node_id,
        ).data()

    sem_fields = {k: v for k, v in props.items() if k.startswith("sem_")}

    return ElementDetail(
        global_id=props.get("global_id"),
        ifc_type=props.get("ifc_type"),
        category=props.get("category"),
        name=props.get("name"),
        storey_name=props.get("storey_name"),
        project_id=props.get("project_id"),
        model_version=props.get("model_version"),
        source_file=props.get("source_file"),
        imported_at=props.get("imported_at"),
        sem_fields=sem_fields,
        materials=[MaterialRef(**m) for m in materials],
        properties=[PropertyValue(**p) for p in properties],
        quantities=[QuantityValue(**q) for q in quantities],
    )


def get_relationship_paths(
    driver: Driver,
    database: str,
    project_id: str,
    global_id: str,
    relationship_types: Optional[List[str]] = None,
    model_version: Optional[str] = None,
) -> RelationshipPathsResult:
    """
    What a specific element connects to — outgoing and incoming edges among
    CONNECTED_TO/HAS_OPENING/FILLS_OPENING/BOUNDED_BY by default. relationship_types
    (if given) is validated against RELATIONSHIP_TYPES and raises on anything unknown;
    callers that want to be lenient with imperfect input should pre-filter before calling.
    """
    if relationship_types:
        rel_types = [
            validate_cypher_name(rt, RELATIONSHIP_TYPES, "relationship_type")
            for rt in relationship_types
        ]
    else:
        rel_types = list(_CONNECTIVITY_RELATIONSHIP_TYPES)

    with _session(driver, database) as session:
        node_id = _resolve_node_id(session, project_id, global_id, model_version)
        if node_id is None:
            return RelationshipPathsResult(global_id=global_id, related=[])

        outgoing = session.run(
            "MATCH (e:GraphNode {id: $id})-[r]->(other:Element) WHERE type(r) IN $rel_types "
            "RETURN other.global_id AS global_id, other.ifc_type AS ifc_type, "
            "other.category AS category, other.name AS name, type(r) AS relationship_type",
            id=node_id, rel_types=rel_types,
        ).data()

        incoming = session.run(
            "MATCH (other:Element)-[r]->(e:GraphNode {id: $id}) WHERE type(r) IN $rel_types "
            "RETURN other.global_id AS global_id, other.ifc_type AS ifc_type, "
            "other.category AS category, other.name AS name, type(r) AS relationship_type",
            id=node_id, rel_types=rel_types,
        ).data()

    related = (
        [RelatedElement(**row, direction="outgoing") for row in outgoing]
        + [RelatedElement(**row, direction="incoming") for row in incoming]
    )
    return RelationshipPathsResult(global_id=global_id, related=related)
