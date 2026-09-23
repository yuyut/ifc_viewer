"""
Deterministic, read-only tools over the C4 IFC graph (c4_graph/, database
`c4-ifc`). Same tool concepts as tools.py, implemented against the real C4
schema: `:IfcNode:<IfcClass>` nodes keyed by `uid = source_tag:GlobalId`,
native IFC relationships, and derived relationships flagged `derived: true`.

C4 rules enforced here:
  - no classification vocabulary: every name / type / long-name match string
    is an argument the caller supplies (and so appears in the trace);
  - no domain thresholds: slab offsets, distances and thicknesses are
    returned raw; any filter bound (`max_top_offset_cm`, ...) is an argument;
  - the only built-in numbers are the geometry tolerances below, and every
    tool that uses one reports it in `meta`;
  - facts keep their `source_tag`; values from different source models are
    returned side by side, never merged.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import neo4j
from neo4j import Driver
from neo4j.spatial import CartesianPoint

# Numerical-noise tolerance for "these two geometric values are equal".
# Not a domain requirement; reported in `meta` wherever it is applied.
GEOMETRY_ZERO_TOLERANCE_CM = 1.0
# Max |top-z difference| for pairing a slab from one model with a slab from
# another (same value derive.py uses for slab/space pairing).
SLAB_PAIRING_Z_TOLERANCE_M = 0.6

MAX_LIMIT = 500
_NON_PRODUCT = "NOT (e:Pset OR e:Property OR e:Type OR e:SourceModel)"
_STOREY_PATH = "(st:IfcBuildingStorey)-[:CONTAINS|AGGREGATES*1..2]->"
_SHAFT_PROXY_NOTE = (
    "The door is a shaft-access-door proxy selected by a name match at graph build "
    "time; it is not a modelled pipe, stack or shaft."
)
_DERIVED_NOTE = "derived from model geometry during graph preprocessing, not an IFC-authored relationship"


def _ent(v: str) -> str:
    return (f"{{entity_key: {v}.uid, global_id: {v}.GlobalId, ifc_class: {v}.ifc_class, "
            f"name: {v}.Name, long_name: {v}.LongName, object_type: {v}.ObjectType, "
            f"predefined_type: {v}.PredefinedType, source_tag: {v}.source_tag}}")


def _storey_of(v: str) -> str:
    return f"head([{_STOREY_PATH}({v}) | st.Name])"


@dataclass
class ToolOutput:
    tool: str
    arguments: dict
    records: List[dict] = field(default_factory=list)
    cypher: str = ""
    derived: bool = False
    message: Optional[str] = None
    error: Optional[str] = None
    truncated: bool = False
    meta: dict = field(default_factory=dict)
    latency_ms: float = 0.0

    @property
    def source_models(self) -> List[str]:
        tags: set = set()

        def walk(x):
            if isinstance(x, dict):
                if isinstance(x.get("source_tag"), str):
                    tags.add(x["source_tag"])
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
        walk(self.records)
        return sorted(tags)


class ToolError(Exception):
    def __init__(self, message: str, candidates: Optional[list] = None):
        super().__init__(message)
        self.candidates = candidates or []


def _clean(x):
    """Neo4j values -> JSON-friendly, dropping nulls."""
    if isinstance(x, CartesianPoint):
        return {"x": round(x.x, 3), "y": round(x.y, 3), "z": round(x.z, 3)}
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items() if v is not None}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    if isinstance(x, float):
        return round(x, 4)
    return x


# ── argument schemas (shared fragments) ─────────────────────────────────────

_STR_LIST = {"type": "array", "items": {"type": "string"}}
_ENTITY_REF = {
    "entity_key": {"type": "string", "description": "Graph key 'source_tag:GlobalId' (preferred)."},
    "global_id": {"type": "string", "description": "IFC GlobalId. Not unique across source models: add source_tag."},
    "source_tag": {"type": "string", "description": "Source model tag, e.g. 'AR', 'ST-A'."},
}
_FILTERS = {
    "ifc_class": {"type": "string", "description": "Exact IFC class label, e.g. 'IfcFlowTerminal' (subclasses are separate labels)."},
    "source_tag": {"type": "string", "description": "Restrict to one source model."},
    "storey_name_contains_all": {**_STR_LIST, "description": "Every string must occur in the storey Name, e.g. ['B棟', '5F']."},
    "name_contains": {**_STR_LIST, "description": "Any of these substrings in Name (case-insensitive)."},
    "long_name_contains": {**_STR_LIST, "description": "Any of these substrings in LongName."},
    "object_type_contains": {**_STR_LIST, "description": "Any of these substrings in ObjectType or in the type object's Name."},
    "predefined_type": {"type": "string", "description": "Exact PredefinedType value."},
}


class C4Tools:
    """Tool registry + implementations, bound to one database."""

    def __init__(self, driver: Driver, database: str):
        self.driver = driver
        self.database = database
        self._labels: Optional[set] = None
        self._rel_types: Optional[set] = None
        self._files: Optional[Dict[str, dict]] = None
        self._tools: Dict[str, tuple[Callable[[dict], ToolOutput], dict]] = {
            "get_model_summary": (self.get_model_summary, {
                "description": "Source models in the graph (file, schema, units) with element counts per IFC class, and derived-relationship counts.",
                "properties": {}}),
            "count_elements": (self.count_elements, {
                "description": "Exact count of elements matching filters, optionally grouped. Use for any 'how many' question.",
                "properties": {**_FILTERS, "group_by": {"type": "array", "items": {"type": "string", "enum": [
                    "source_tag", "ifc_class", "storey", "object_type", "predefined_type", "name", "long_name"]},
                    "description": "Group counts by these keys ('storey' groups by source_tag + storey Name)."}}}),
            "find_elements": (self.find_elements, {
                "description": "List elements matching filters with their storey, placement and IFC attributes (e.g. IfcSite RefLatitude, IfcDoor OverallWidth).",
                "properties": {**_FILTERS, "limit": {"type": "integer"}}}),
            "list_values": (self.list_values, {
                "description": ("Distinct values the IFC files actually store for one attribute of one class "
                                "(e.g. IfcSpace LongName, IfcFlowTerminal ObjectType), with counts per source model. "
                                "Use it to find the exact strings (often not English) before filtering by name."),
                "properties": {"ifc_class": _FILTERS["ifc_class"],
                               "attribute": {"type": "string", "enum": ["Name", "LongName", "ObjectType", "PredefinedType", "type_name"]},
                               "contains": {"type": "string", "description": "Optional substring filter on the value."},
                               "limit": {"type": "integer"}},
                "required": ["ifc_class", "attribute"]}),
            "list_storeys": (self.list_storeys, {
                "description": "Building storeys with elevation, building and source model. Use to resolve or disambiguate storey names.",
                "properties": {"name_contains_all": _FILTERS["storey_name_contains_all"], "source_tag": _FILTERS["source_tag"]}}),
            "get_storey_contents": (self.get_storey_contents, {
                "description": "Elements and spaces on a storey, counted per IFC class. Identify the storey by entity reference or name strings.",
                "properties": {**_ENTITY_REF, "storey_name_contains_all": _FILTERS["storey_name_contains_all"]}}),
            "get_spaces": (self.get_spaces, {
                "description": "IfcSpace nodes matching name filters, with storey, bounding-box size and a summary of contained elements (class/ObjectType counts).",
                "properties": {k: _FILTERS[k] for k in ("source_tag", "storey_name_contains_all", "name_contains", "long_name_contains")} | {"limit": {"type": "integer"}}}),
            "get_space_contents": (self.get_space_contents, {
                "description": "Elements contained in one IfcSpace (IfcRelContainedInSpatialStructure).",
                "properties": dict(_ENTITY_REF)}),
            "get_element": (self.get_element, {
                "description": "All stored attributes of one entity: IFC attributes, source file, geometry/bbox, spatial parents, type, property-set names.",
                "properties": dict(_ENTITY_REF)}),
            "get_properties": (self.get_properties, {
                "description": "Property sets / quantities of one entity, including those inherited from its type object.",
                "properties": {**_ENTITY_REF, "pset_name_contains": {"type": "string"}, "property_name_contains": {"type": "string"}}}),
            "find_by_property": (self.find_by_property, {
                "description": ("Elements having a property (or property set) matching name and value filters. "
                                "Values are raw, in the source model's units. Only for properties actually "
                                "AUTHORED in the IFC file (get_properties on one entity first if unsure what "
                                "exists). Distances to a door/shaft/riser/pipe and a slab's offset from its "
                                "storey are USUALLY NOT stored properties in these files — compute them with "
                                "get_nearest_shaft_door / find_slabs / get_overlapping_slabs instead."),
                "properties": {k: _FILTERS[k] for k in ("ifc_class", "source_tag", "storey_name_contains_all")} | {
                    "pset_name_contains": {"type": "string"}, "property_name": {"type": "string", "description": "Exact property Name."},
                    "value_equals": {"type": ["string", "number", "boolean"]}, "value_min": {"type": "number"},
                    "value_max": {"type": "number"}, "value_contains": {"type": "string"}, "limit": {"type": "integer"}}}),
            "get_relationship_paths": (self.get_relationship_paths, {
                "description": "Relationships of one entity (native IFC and derived, each flagged) and the entities on the other end. Reports which types were searched, so absence is provable.",
                "properties": {**_ENTITY_REF, "relationship_types": _STR_LIST,
                               "direction": {"type": "string", "enum": ["any", "outgoing", "incoming"]}, "limit": {"type": "integer"}}}),
            "get_nearest_shaft_door": (self.get_nearest_shaft_door, {
                "description": ("Derived: horizontal distance from a space or fixture to the nearest "
                                "shaft-access-door proxy on the same storey. THE way to answer 'how far is X "
                                "from the shaft/riser/stack/pipe/管道間' — this graph has no pipe segments, so "
                                "there is no stored distance property; it is always computed from placement "
                                "coordinates by this tool. Give one entity, or filters plus order to rank many."),
                "properties": {**_ENTITY_REF, **{k: _FILTERS[k] for k in ("ifc_class", "storey_name_contains_all", "long_name_contains", "object_type_contains")},
                               "order": {"type": "string", "enum": ["asc", "desc"]}, "limit": {"type": "integer"}}}),
            "find_slabs": (self.find_slabs, {
                "description": "Slabs with bbox thickness, top-face offset from their storey (cm, negative = below storey level) and opening count. Offset bounds are optional filters.",
                "properties": {k: _FILTERS[k] for k in ("source_tag", "storey_name_contains_all", "object_type_contains")} | {
                    "max_top_offset_cm": {"type": "number"}, "min_top_offset_cm": {"type": "number"},
                    "has_openings": {"type": "boolean"}, "limit": {"type": "integer"}}}),
            "get_overlapping_slabs": (self.get_overlapping_slabs, {
                "description": "Derived: slabs lying under spaces (XY bbox overlap, possibly from another source model), with overlap area, slab thickness, top offset from storey and openings under the space. Give one space, or space filters.",
                "properties": {**_ENTITY_REF, **{k: _FILTERS[k] for k in ("storey_name_contains_all", "long_name_contains", "name_contains")},
                               "slab_source_tag": {"type": "string"}, "max_top_offset_cm": {"type": "number"},
                               "min_top_offset_cm": {"type": "number"}, "limit": {"type": "integer"}}}),
            "compare_slabs_across_models": (self.compare_slabs_across_models, {
                "description": "Derived: pair slabs of two source models by geometry and report thickness / top-level differences side by side.",
                "properties": {"source_tag_a": {"type": "string"}, "source_tag_b": {"type": "string"},
                               "storey_name_contains_all": _FILTERS["storey_name_contains_all"],
                               "only_differences": {"type": "boolean"}, "limit": {"type": "integer"}},
                "required": ["source_tag_a", "source_tag_b"]}),
        }

    # ── registry ─────────────────────────────────────────────────────────────

    @property
    def names(self) -> List[str]:
        return list(self._tools)

    def openai_schemas(self) -> List[dict]:
        out = []
        for name, (_, spec) in self._tools.items():
            params = {"type": "object", "properties": spec["properties"]}
            if spec.get("required"):
                params["required"] = spec["required"]
            out.append({"type": "function", "function": {
                "name": name, "description": spec["description"], "parameters": params}})
        return out

    def call(self, name: str, arguments: Optional[dict]) -> ToolOutput:
        arguments = dict(arguments or {})
        t0 = time.perf_counter()
        if name not in self._tools:
            out = ToolOutput(name, arguments, error=f"Unknown tool {name!r}. Available: {self.names}")
        else:
            fn, spec = self._tools[name]
            unknown = sorted(set(arguments) - set(spec["properties"]))
            for k in unknown:
                arguments.pop(k)
            try:
                out = fn(arguments)
            except ToolError as exc:
                out = ToolOutput(name, arguments, records=_clean(exc.candidates), error=str(exc))
            except neo4j.exceptions.Neo4jError as exc:
                out = ToolOutput(name, arguments, error=f"Neo4j error: {exc.message}")
            if unknown:
                out.meta["ignored_arguments"] = unknown
        out.arguments = arguments
        out.records = self._with_filenames(out.records)
        out.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return out

    # ── helpers ──────────────────────────────────────────────────────────────

    def _run(self, cypher: str, **params) -> List[dict]:
        with self.driver.session(database=self.database,
                                 notifications_min_severity=neo4j.NotificationMinimumSeverity.OFF) as s:
            return [dict(r) for r in s.run(cypher, **params)]

    def labels(self) -> set:
        if self._labels is None:
            self._labels = {r["label"] for r in self._run("CALL db.labels() YIELD label RETURN label")}
        return self._labels

    def rel_types(self) -> set:
        if self._rel_types is None:
            self._rel_types = {r["t"] for r in self._run(
                "CALL db.relationshipTypes() YIELD relationshipType AS t RETURN t")}
        return self._rel_types

    def source_files(self) -> Dict[str, dict]:
        if self._files is None:
            self._files = {r["tag"]: r for r in self._run(
                "MATCH (m:SourceModel) RETURN m.source_tag AS tag, m.file_name AS file_name, "
                "m.schema AS schema, m.length_unit_to_m AS length_unit_to_m")}
        return self._files

    def _with_filenames(self, records):
        files = self.source_files()

        def walk(x):
            if isinstance(x, dict):
                y = {k: walk(v) for k, v in x.items()}
                if "entity_key" in y and y.get("source_tag") in files:
                    y.setdefault("source_filename", files[y["source_tag"]]["file_name"])
                return y
            if isinstance(x, list):
                return [walk(v) for v in x]
            return x
        return walk(records)

    def _label(self, ifc_class: Optional[str]) -> Optional[str]:
        """Label to MATCH on. None means a well-formed IFC class with no nodes
        in this graph (callers answer 0 / empty, "not modelled")."""
        if not ifc_class:
            return "IfcNode"
        if not re.fullmatch(r"Ifc[A-Za-z0-9]+", ifc_class) or ifc_class == "IfcNode":
            raise ToolError(f"{ifc_class!r} is not an IFC class name (expected e.g. 'IfcSlab').")
        return ifc_class if ifc_class in self.labels() else None

    def _present_classes(self) -> List[str]:
        return sorted(l for l in self.labels() if l.startswith("Ifc") and l != "IfcNode")

    def _not_modelled(self, name: str, args: dict, cls: str) -> ToolOutput:
        return ToolOutput(name, args, records=[{"ifc_class": cls, "count": 0}] if name == "count_elements" else [],
                          message=f"No {cls} is modelled in this graph (0 nodes). Classes present: {self._present_classes()}",
                          meta={"class_absent_from_graph": cls})

    @staticmethod
    def _limit(args: dict, default: int = 50) -> int:
        return max(1, min(int(args.get("limit") or default), MAX_LIMIT))

    @staticmethod
    def _as_list(v) -> Optional[List[str]]:
        if v is None or v == []:
            return None
        return [v] if isinstance(v, str) else [str(x) for x in v]

    def _where(self, args: dict, var: str = "e", params: Optional[dict] = None) -> tuple[List[str], dict]:
        params = {} if params is None else params
        parts: List[str] = []
        if not args.get("ifc_class") and var == "e":
            parts.append(_NON_PRODUCT)
        if args.get("source_tag"):
            parts.append(f"{var}.source_tag = $source_tag")
            params["source_tag"] = args["source_tag"]
        if args.get("predefined_type"):
            parts.append(f"{var}.PredefinedType = $predefined_type")
            params["predefined_type"] = args["predefined_type"]
        for arg, attr in (("name_contains", "Name"), ("long_name_contains", "LongName")):
            terms = self._as_list(args.get(arg))
            if terms:
                parts.append(f"any(t IN ${arg} WHERE toLower(coalesce({var}.{attr}, '')) CONTAINS toLower(t))")
                params[arg] = terms
        terms = self._as_list(args.get("object_type_contains"))
        if terms:
            parts.append(
                f"(any(t IN $object_type_contains WHERE toLower(coalesce({var}.ObjectType, '')) CONTAINS toLower(t)) "
                f"OR EXISTS {{ ({var})-[:OF_TYPE]->(ty) WHERE any(t IN $object_type_contains "
                f"WHERE toLower(coalesce(ty.Name, '')) CONTAINS toLower(t)) }})")
            params["object_type_contains"] = terms
        terms = self._as_list(args.get("storey_name_contains_all"))
        if terms:
            parts.append(f"EXISTS {{ MATCH {_STOREY_PATH}({var}) WHERE all(t IN $storey_terms "
                         f"WHERE toLower(coalesce(st.Name, '')) CONTAINS toLower(t)) }}")
            params["storey_terms"] = terms
        return parts, params

    def _resolve(self, args: dict, expect_class: Optional[str] = None) -> dict:
        key, gid, tag = args.get("entity_key"), args.get("global_id"), args.get("source_tag")
        if key:
            rows = self._run(f"MATCH (e:IfcNode {{uid: $k}}) RETURN {_ent('e')} AS e", k=key)
        elif gid:
            rows = self._run(f"MATCH (e:IfcNode {{GlobalId: $g}}) WHERE $t IS NULL OR e.source_tag = $t "
                             f"RETURN {_ent('e')} AS e ORDER BY e.source_tag", g=gid, t=tag)
        else:
            raise ToolError("An entity reference is required: entity_key, or global_id (+ source_tag).")
        if not rows:
            raise ToolError(f"No entity found for {key or gid!r}" + (f" in {tag!r}" if tag else "") + ".")
        if len(rows) > 1:
            raise ToolError(
                f"GlobalId {gid!r} exists in {len(rows)} source models; pass source_tag or entity_key.",
                candidates=[r["e"] for r in rows])
        e = rows[0]["e"]
        if expect_class and e["ifc_class"] != expect_class:
            raise ToolError(f"{e['entity_key']} is an {e['ifc_class']}, expected {expect_class}.", [e])
        return e

    # ── tools ────────────────────────────────────────────────────────────────

    def get_model_summary(self, args: dict) -> ToolOutput:
        q_models = ("MATCH (m:SourceModel) RETURN m.source_tag AS source_tag, m.file_name AS file_name, "
                    "m.schema AS schema, m.view_definition AS view_definition, "
                    "m.length_unit_to_m AS length_unit_to_m ORDER BY source_tag")
        q_counts = (f"MATCH (e:IfcNode) WHERE {_NON_PRODUCT} AND e.ifc_class STARTS WITH 'Ifc' "
                    "RETURN e.source_tag AS source_tag, e.ifc_class AS ifc_class, count(*) AS n")
        q_derived = ("MATCH ()-[r]->() WHERE r.derived = true "
                     "RETURN type(r) AS relationship_type, count(*) AS n")
        models = self._run(q_models)
        counts = self._run(q_counts)
        for m in models:
            m["counts_by_ifc_class"] = dict(sorted(
                ((c["ifc_class"], c["n"]) for c in counts if c["source_tag"] == m["source_tag"]),
                key=lambda kv: -kv[1]))
        derived = self._run(q_derived)
        return ToolOutput("get_model_summary", args, records=_clean(models), cypher="\n".join([q_models, q_counts, q_derived]),
                          meta={"derived_relationships": {d["relationship_type"]: d["n"] for d in derived},
                                "units": "geo_* / placement in metres; raw IFC attributes and quantities in each model's length unit"})

    def count_elements(self, args: dict) -> ToolOutput:
        label = self._label(args.get("ifc_class"))
        if label is None:
            return self._not_modelled("count_elements", args, args["ifc_class"])
        parts, params = self._where(args)
        group_by = [g for g in (args.get("group_by") or [])]
        exprs = {"source_tag": "e.source_tag", "ifc_class": "e.ifc_class", "object_type": "e.ObjectType",
                 "predefined_type": "e.PredefinedType", "name": "e.Name", "long_name": "e.LongName"}
        bad = [g for g in group_by if g not in exprs and g != "storey"]
        if bad:
            raise ToolError(f"Unsupported group_by {bad}; use {sorted(exprs) + ['storey']}.")
        where = f"WHERE {' AND '.join(parts)} " if parts else ""
        if not group_by:
            cypher = (f"MATCH (e:{label}) {where}WITH e.source_tag AS t, count(e) AS n "
                      "WITH collect({source_tag: t, count: n}) AS per "
                      "RETURN reduce(s = 0, x IN per | s + x.count) AS count, per AS by_source_tag")
        else:
            cols = []
            for g in group_by:
                if g == "storey":
                    cols += ["e.source_tag AS source_tag"] if "source_tag" not in group_by else []
                    cols.append(f"{_storey_of('e')} AS storey")
                else:
                    cols.append(f"{exprs[g]} AS {g}")
            cypher = f"MATCH (e:{label}) {where}RETURN {', '.join(cols)}, count(e) AS count ORDER BY count DESC LIMIT {MAX_LIMIT}"
        rows = self._run(cypher, **params)
        msg = None
        if not group_by and rows and rows[0]["count"] == 0:
            msg = "No matching elements are modelled in this graph (count is 0)."
        return ToolOutput("count_elements", args, records=_clean(rows), cypher=cypher, message=msg,
                          meta={"exact_class_match": bool(args.get("ifc_class"))})

    def find_elements(self, args: dict) -> ToolOutput:
        label = self._label(args.get("ifc_class"))
        if label is None:
            return self._not_modelled("find_elements", args, args["ifc_class"])
        parts, params = self._where(args)
        limit = self._limit(args)
        where = f"WHERE {' AND '.join(parts)} " if parts else ""
        cypher = (f"MATCH (e:{label}) {where}"
                  f"RETURN {_ent('e')} AS entity, {_storey_of('e')} AS storey, properties(e) AS props "
                  f"ORDER BY e.source_tag, e.Name LIMIT {limit + 1}")
        rows = self._run(cypher, **params)
        truncated = len(rows) > limit
        skip = {"uid", "GlobalId", "ifc_class", "Name", "LongName", "ObjectType", "PredefinedType",
                "source_tag", "step_id"}
        recs = []
        for r in rows[:limit]:
            e = r["entity"]
            e["storey"] = r["storey"]
            e["attributes"] = {k: v for k, v in r["props"].items() if k not in skip}
            recs.append(e)
        return ToolOutput("find_elements", args, records=_clean(recs), cypher=cypher, truncated=truncated,
                          message=None if recs else self._no_match(label, args))

    def list_values(self, args: dict) -> ToolOutput:
        label = self._label(args.get("ifc_class"))
        if label is None or label == "IfcNode":
            if label == "IfcNode":
                raise ToolError("ifc_class is required.")
            return self._not_modelled("list_values", args, args["ifc_class"])
        attr = args.get("attribute")
        if attr not in ("Name", "LongName", "ObjectType", "PredefinedType", "type_name"):
            raise ToolError("attribute must be one of Name, LongName, ObjectType, PredefinedType, type_name.")
        expr = "head([(e)-[:OF_TYPE]->(t) | t.Name])" if attr == "type_name" else f"e.{attr}"
        limit = self._limit(args, 100)
        cypher = (f"MATCH (e:{label}) WITH e, {expr} AS value "
                  "WHERE $c IS NULL OR toLower(coalesce(value, '')) CONTAINS toLower($c) "
                  "RETURN value, e.source_tag AS source_tag, count(*) AS count "
                  f"ORDER BY count DESC LIMIT {limit + 1}")
        rows = self._run(cypher, c=args.get("contains"))
        return ToolOutput("list_values", args, records=_clean(rows[:limit]), cypher=cypher, truncated=len(rows) > limit,
                          message=None if rows else f"No {label} has a matching {attr} value.")

    def _total(self, label: str) -> int:
        return self._run(f"MATCH (e:{label}) RETURN count(e) AS n")[0]["n"]

    def _no_match(self, label: str, args: dict) -> str:
        """Empty-result message that separates 'nothing matched these filters'
        from 'nothing of this class is modelled at all'."""
        total = self._total(label)
        used = {k: v for k, v in args.items() if k not in ("limit",) and v not in (None, [], "")}
        if total == 0:
            return f"No {label} is modelled in this graph (0 nodes)."
        return (f"No {label} matches the filters {used}; {total} {label} node(s) exist in the graph. "
                "The search strings may not be the ones the files use (see list_values).")

    def list_storeys(self, args: dict) -> ToolOutput:
        terms = self._as_list(args.get("name_contains_all"))
        cypher = ("MATCH (st:IfcBuildingStorey) "
                  "WHERE ($tag IS NULL OR st.source_tag = $tag) "
                  "AND ($terms IS NULL OR all(t IN $terms WHERE toLower(coalesce(st.Name, '')) CONTAINS toLower(t))) "
                  "OPTIONAL MATCH (b:IfcBuilding)-[:AGGREGATES]->(st) "
                  f"RETURN {_ent('st')} AS storey, st.Elevation AS elevation_raw, st.Elevation_m AS elevation_m, "
                  f"b.uid AS building_key, b.Name AS building_name, "
                  "COUNT { (st)-[:CONTAINS|AGGREGATES]->() } AS direct_children "
                  "ORDER BY st.source_tag, st.Elevation_m")
        rows = self._run(cypher, tag=args.get("source_tag"), terms=terms)
        recs = [{**r["storey"], **{k: v for k, v in r.items() if k != "storey"}} for r in rows]
        msg = None
        names = [r.get("name") for r in recs]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            msg = f"Storey names occurring more than once (distinct entities, possibly different source models): {dup}"
        return ToolOutput("list_storeys", args, records=_clean(recs), cypher=cypher, message=msg)

    def get_storey_contents(self, args: dict) -> ToolOutput:
        if args.get("entity_key") or args.get("global_id"):
            st = self._resolve(args, "IfcBuildingStorey")
            keys = [st["entity_key"]]
        else:
            terms = self._as_list(args.get("storey_name_contains_all"))
            if not terms:
                raise ToolError("Identify the storey by entity reference or storey_name_contains_all.")
            keys = [r["k"] for r in self._run(
                "MATCH (st:IfcBuildingStorey) WHERE all(t IN $terms WHERE toLower(coalesce(st.Name,'')) CONTAINS toLower(t)) "
                "AND ($tag IS NULL OR st.source_tag = $tag) RETURN st.uid AS k", terms=terms, tag=args.get("source_tag"))]
            if not keys:
                raise ToolError(f"No storey name contains all of {terms}.")
        cypher = (f"MATCH (st:IfcBuildingStorey) WHERE st.uid IN $keys "
                  f"MATCH (st)-[:CONTAINS|AGGREGATES*1..2]->(e) WITH DISTINCT st, e "
                  f"RETURN st.uid AS storey_key, st.Name AS storey, st.source_tag AS source_tag, "
                  f"e.ifc_class AS ifc_class, count(e) AS count ORDER BY storey_key, count DESC")
        rows = self._run(cypher, keys=keys)
        msg = (f"{len(keys)} storeys matched; results are grouped per storey." if len(keys) > 1 else None)
        return ToolOutput("get_storey_contents", args, records=_clean(rows), cypher=cypher, message=msg)

    def get_spaces(self, args: dict) -> ToolOutput:
        a = {**args, "ifc_class": "IfcSpace"}
        parts, params = self._where(a)
        limit = self._limit(args, 200)
        where = f"WHERE {' AND '.join(parts)} " if parts else ""
        cypher = (f"MATCH (e:IfcSpace) {where}"
                  "OPTIONAL MATCH (st:IfcBuildingStorey)-[:AGGREGATES]->(e) "
                  "OPTIONAL MATCH (e)-[:CONTAINS]->(c) "
                  "WITH e, st, c.ifc_class AS cc, c.ObjectType AS cot, count(c) AS n "
                  "WITH e, st, collect(CASE WHEN cc IS NULL THEN NULL ELSE {ifc_class: cc, object_type: cot, count: n} END) AS contained "
                  f"RETURN {_ent('e')} AS entity, st.Name AS storey, st.uid AS storey_key, "
                  "e.geo_dx_m AS bbox_dx_m, e.geo_dy_m AS bbox_dy_m, e.geo_min_z_m AS bbox_min_z_m, "
                  "e.geo_max_z_m AS bbox_max_z_m, contained "
                  f"ORDER BY e.source_tag, storey, e.Name LIMIT {limit + 1}")
        rows = self._run(cypher, **params)
        recs = [{**r["entity"], **{k: v for k, v in r.items() if k != "entity"}} for r in rows[:limit]]
        return ToolOutput("get_spaces", args, records=_clean(recs), cypher=cypher, truncated=len(rows) > limit,
                          message=None if recs else self._no_match("IfcSpace", args))

    def get_space_contents(self, args: dict) -> ToolOutput:
        sp = self._resolve(args, "IfcSpace")
        cypher = (f"MATCH (s:IfcSpace {{uid: $k}})-[:CONTAINS]->(e) "
                  f"RETURN {_ent('e')} AS entity, e.placement AS placement ORDER BY e.ifc_class, e.ObjectType")
        rows = self._run(cypher, k=sp["entity_key"])
        recs = [{**r["entity"], "placement": r["placement"]} for r in rows]
        return ToolOutput("get_space_contents", args, records=_clean([{"space": sp, "contained": recs}]), cypher=cypher,
                          message=None if recs else "No element is contained in this space in the IFC model.")

    def get_element(self, args: dict) -> ToolOutput:
        e = self._resolve(args)
        cypher = ("MATCH (e:IfcNode {uid: $k}) "
                  "OPTIONAL MATCH p = (anc)-[:AGGREGATES|CONTAINS*1..6]->(e) "
                  "WITH e, anc, min(length(p)) AS hops ORDER BY hops "
                  "WITH e, [x IN collect({entity_key: anc.uid, ifc_class: anc.ifc_class, name: anc.Name, "
                  "long_name: anc.LongName, hops: hops}) WHERE x.entity_key IS NOT NULL] AS parents "
                  "OPTIONAL MATCH (e)-[:OF_TYPE]->(t) "
                  "RETURN properties(e) AS props, labels(e) AS labels, parents, "
                  "t {entity_key: t.uid, ifc_class: t.ifc_class, name: t.Name} AS type, "
                  "[(e)-[:HAS_PSET]->(p:Pset) | p.Name] AS instance_psets, "
                  "[(e)-[:OF_TYPE]->()-[:HAS_PSET]->(p:Pset) | p.Name] AS type_psets")
        r = self._run(cypher, k=e["entity_key"])[0]
        rec = {**e, "attributes": {k: v for k, v in r["props"].items() if k not in ("uid",)},
               "labels": r["labels"], "spatial_parents": r["parents"], "type": r["type"],
               "instance_psets": sorted(r["instance_psets"]), "type_psets": sorted(r["type_psets"])}
        return ToolOutput("get_element", args, records=_clean([rec]), cypher=cypher)

    def get_properties(self, args: dict) -> ToolOutput:
        e = self._resolve(args)
        filt = ("WHERE ($pset IS NULL OR toLower(p.Name) CONTAINS toLower($pset)) "
                "AND ($prop IS NULL OR toLower(pr.Name) CONTAINS toLower($prop)) ")
        ret = ("RETURN origin, p.Name AS pset, p.ifc_class AS pset_class, pr.Name AS property, "
               "pr.NominalValue AS value, pr.value_type AS value_type")
        cypher = ("CALL (){ "
                  f"MATCH (e:IfcNode {{uid: $k}})-[:HAS_PSET]->(p:Pset)-[:HAS_PROP]->(pr) {filt}"
                  "RETURN 'instance' AS origin, p, pr "
                  "UNION ALL "
                  f"MATCH (e:IfcNode {{uid: $k}})-[:OF_TYPE]->()-[:HAS_PSET]->(p:Pset)-[:HAS_PROP]->(pr) {filt}"
                  "RETURN 'type' AS origin, p, pr } "
                  f"{ret} ORDER BY origin, pset, property")
        rows = self._run(cypher, k=e["entity_key"], pset=args.get("pset_name_contains"),
                         prop=args.get("property_name_contains"))
        unit = self.source_files().get(e["source_tag"], {}).get("length_unit_to_m")
        return ToolOutput("get_properties", args, records=_clean([{"entity": e, "properties": rows}]), cypher=cypher,
                          message=None if rows else "No matching property is stored on this entity or its type.",
                          meta={"length_unit_to_m": unit})

    def find_by_property(self, args: dict) -> ToolOutput:
        if not args.get("property_name") and not args.get("pset_name_contains"):
            raise ToolError("Give property_name and/or pset_name_contains.")
        label = self._label(args.get("ifc_class"))
        if label is None:
            return self._not_modelled("find_by_property", args, args["ifc_class"])
        parts, params = self._where(args)
        conds =["($pset IS NULL OR toLower(p.Name) CONTAINS toLower($pset))",
                 "($prop IS NULL OR pr.Name = $prop)"]
        params.update(pset=args.get("pset_name_contains"), prop=args.get("property_name"))
        v = args.get("value_equals")
        if isinstance(v, bool):
            conds.append("pr.NominalValue = $veq"); params["veq"] = v
        elif isinstance(v, (int, float)):
            conds.append("abs(toFloatOrNull(pr.NominalValue) - $veq) < 1e-9"); params["veq"] = float(v)
        elif v is not None:
            conds.append("toStringOrNull(pr.NominalValue) = $veq"); params["veq"] = str(v)
        if args.get("value_min") is not None:
            conds.append("toFloatOrNull(pr.NominalValue) >= $vmin"); params["vmin"] = float(args["value_min"])
        if args.get("value_max") is not None:
            conds.append("toFloatOrNull(pr.NominalValue) <= $vmax"); params["vmax"] = float(args["value_max"])
        if args.get("value_contains"):
            conds.append("toLower(toStringOrNull(pr.NominalValue)) CONTAINS toLower($vc)"); params["vc"] = args["value_contains"]
        limit = self._limit(args, 100)
        where = f"WHERE {' AND '.join(parts)} " if parts else ""
        cypher = (f"MATCH (e:{label}) {where}"
                  "MATCH (e)-[:HAS_PSET|OF_TYPE*1..2]->(p:Pset)-[:HAS_PROP]->(pr) "
                  f"WHERE {' AND '.join(conds)} "
                  f"RETURN {_ent('e')} AS entity, {_storey_of('e')} AS storey, p.Name AS pset, pr.Name AS property, "
                  f"pr.NominalValue AS value, pr.value_type AS value_type "
                  f"ORDER BY e.source_tag, storey, e.Name LIMIT {limit + 1}")
        rows = self._run(cypher, **params)
        recs = [{**r["entity"], **{k: x for k, x in r.items() if k != "entity"}} for r in rows[:limit]]
        units = {t: f.get("length_unit_to_m") for t, f in self.source_files().items()}
        return ToolOutput("find_by_property", args, records=_clean(recs), cypher=cypher, truncated=len(rows) > limit,
                          message=None if recs else ("No " + label + " has a matching property value. " + self._no_match(label, args)),
                          meta={"length_unit_to_m_by_source": units})

    def get_relationship_paths(self, args: dict) -> ToolOutput:
        e = self._resolve(args)
        live = self.rel_types()
        requested = self._as_list(args.get("relationship_types"))
        if requested:
            unknown = [t for t in requested if t not in live]
            types = [t for t in requested if t in live]
        else:
            unknown, types = [], sorted(live - {"HAS_PSET", "HAS_PROP"})
        direction = args.get("direction") or "any"
        pat = {"outgoing": "(e)-[r]->(o)", "incoming": "(e)<-[r]-(o)", "any": "(e)-[r]-(o)"}[direction]
        limit = self._limit(args, 100)
        cypher = (f"MATCH (e:IfcNode {{uid: $k}}) MATCH {pat} WHERE type(r) IN $types "
                  "RETURN type(r) AS relationship_type, "
                  "CASE WHEN startNode(r) = e THEN 'outgoing' ELSE 'incoming' END AS direction, "
                  "coalesce(r.derived, false) AS derived, properties(r) AS relationship_properties, "
                  f"{_ent('o')} AS other ORDER BY relationship_type LIMIT {limit + 1}")
        rows = self._run(cypher, k=e["entity_key"], types=types) if types else []
        counts: Dict[str, int] = {}
        for r in rows[:limit]:
            counts[r["relationship_type"]] = counts.get(r["relationship_type"], 0) + 1
        msg_parts = []
        if not rows:
            msg_parts.append(f"No relationship of types {types} is stored for this entity.")
        if unknown:
            msg_parts.append(f"Relationship types {unknown} do not occur anywhere in this graph.")
        out = ToolOutput("get_relationship_paths", args, records=_clean([{"entity": e, "related": rows[:limit]}]),
                         cypher=cypher, truncated=len(rows) > limit, message=" ".join(msg_parts) or None,
                         derived=any(r["derived"] for r in rows),
                         meta={"searched_relationship_types": types + unknown, "counts": counts,
                               "types_absent_from_graph": unknown})
        if out.derived:
            out.meta["derived_note"] = _DERIVED_NOTE
        return out

    def get_nearest_shaft_door(self, args: dict) -> ToolOutput:
        params: Dict[str, Any] = {}
        if args.get("entity_key") or args.get("global_id"):
            x = self._resolve(args)
            where, params["k"] = "e.uid = $k", x["entity_key"]
        else:
            parts, params = self._where({**args, "source_tag": args.get("source_tag")})
            where = " AND ".join(parts) or "true"
        label = self._label(args.get("ifc_class"))
        if label is None:
            return self._not_modelled("get_nearest_shaft_door", args, args["ifc_class"])
        order ="DESC" if (args.get("order") or "asc") == "desc" else "ASC"
        limit = self._limit(args)
        cypher = (f"MATCH (e:{label})-[r:NEAREST_SHAFT_DOOR]->(d:IfcDoor) WHERE {where} "
                  f"RETURN {_ent('e')} AS from_entity, {_storey_of('e')} AS storey, "
                  "r.dist_m AS distance_m, r.dist_cm AS distance_cm, r.basis AS basis, "
                  "r.door_match_string AS door_match_string, "
                  f"{_ent('d')} AS shaft_door_proxy, true AS derived "
                  f"ORDER BY r.dist_m {order} LIMIT {limit + 1}")
        rows = self._run(cypher, **params)
        built = [r["p"] for r in self._run(
            "MATCH ()-[r:NEAREST_SHAFT_DOOR]->() RETURN DISTINCT r.door_match_string AS p LIMIT 5")]
        msg = None
        if not rows:
            msg = ("No NEAREST_SHAFT_DOOR relation exists in this graph (no door matched the build-time name "
                   "match, or no spaces/fixtures are modelled)." if not built else
                   f"No NEAREST_SHAFT_DOOR relation for the requested entities: their storey has no door whose "
                   f"name/type contains {built}, or they have no placement.")
        return ToolOutput("get_nearest_shaft_door", args, records=_clean(rows[:limit]), cypher=cypher, derived=True,
                          truncated=len(rows) > limit, message=msg,
                          meta={"derived_note": _DERIVED_NOTE, "proxy_note": _SHAFT_PROXY_NOTE,
                                "door_match_strings_used_at_build": built})

    def find_slabs(self, args: dict) -> ToolOutput:
        parts, params = self._where({**args, "ifc_class": "IfcSlab"})
        if args.get("max_top_offset_cm") is not None:
            parts.append("e.drv_top_offset_from_storey_cm <= $maxo"); params["maxo"] = float(args["max_top_offset_cm"])
        if args.get("min_top_offset_cm") is not None:
            parts.append("e.drv_top_offset_from_storey_cm >= $mino"); params["mino"] = float(args["min_top_offset_cm"])
        if args.get("has_openings") is not None:
            parts.append(("" if args["has_openings"] else "NOT ") + "EXISTS { (:IfcOpeningElement)-[:VOIDS]->(e) }")
        limit = self._limit(args, 200)
        where = f"WHERE {' AND '.join(parts)} " if parts else ""
        cypher = (f"MATCH (e:IfcSlab) {where}"
                  f"RETURN {_ent('e')} AS entity, {_storey_of('e')} AS storey, e.geo_status AS geo_status, "
                  "round(e.geo_dz_m * 100, 1) AS bbox_thickness_cm, e.drv_top_offset_from_storey_cm AS top_offset_from_storey_cm, "
                  "[e.geo_min_x_m, e.geo_min_y_m, e.geo_max_x_m, e.geo_max_y_m] AS xy_bbox_m, "
                  "COUNT { (:IfcOpeningElement)-[:VOIDS]->(e) } AS opening_count "
                  f"ORDER BY e.source_tag, storey LIMIT {limit + 1}")
        rows = self._run(cypher, **params)
        recs = [{**r["entity"], **{k: x for k, x in r.items() if k != "entity"}} for r in rows[:limit]]
        return ToolOutput("find_slabs", args, records=_clean(recs), cypher=cypher, truncated=len(rows) > limit,
                          message=None if recs else self._no_match("IfcSlab", args),
                          meta={"top_offset_basis": "bbox top face minus storey placement z, derived (drv_top_offset_from_storey_cm)",
                                "slabs_without_geometry_have_no_offset": True})

    def get_overlapping_slabs(self, args: dict) -> ToolOutput:
        params: Dict[str, Any] = {}
        if args.get("entity_key") or args.get("global_id"):
            sp = self._resolve(args, "IfcSpace")
            parts, params["k"] = ["e.uid = $k"], sp["entity_key"]
        else:
            parts, params = self._where({**args, "ifc_class": "IfcSpace", "source_tag": None})
        if args.get("slab_source_tag"):
            parts.append("sl.source_tag = $slab_tag"); params["slab_tag"] = args["slab_source_tag"]
        if args.get("max_top_offset_cm") is not None:
            parts.append("sl.drv_top_offset_from_storey_cm <= $maxo"); params["maxo"] = float(args["max_top_offset_cm"])
        if args.get("min_top_offset_cm") is not None:
            parts.append("sl.drv_top_offset_from_storey_cm >= $mino"); params["mino"] = float(args["min_top_offset_cm"])
        limit = self._limit(args, 200)
        cypher = ("MATCH (sl:IfcSlab)-[u:UNDER]->(e:IfcSpace) "
                  f"WHERE {' AND '.join(parts) or 'true'} "
                  f"RETURN {_ent('e')} AS space, {_storey_of('e')} AS space_storey, "
                  f"{_ent('sl')} AS slab, {_storey_of('sl')} AS slab_storey, "
                  "u.overlap_m2 AS overlap_m2, u.dz_m AS slab_top_to_space_bottom_m, u.cross_model AS cross_model, "
                  "round(sl.geo_dz_m * 100, 1) AS slab_bbox_thickness_cm, "
                  "sl.drv_top_offset_from_storey_cm AS slab_top_offset_from_storey_cm, "
                  "[sl.geo_min_x_m, sl.geo_min_y_m, sl.geo_max_x_m, sl.geo_max_y_m] AS slab_xy_bbox_m, "
                  "[(o:IfcOpeningElement)-[:VOIDS]->(sl) WHERE o.geo_status = 'ok' "
                  "AND o.geo_min_x_m < e.geo_max_x_m AND o.geo_max_x_m > e.geo_min_x_m "
                  "AND o.geo_min_y_m < e.geo_max_y_m AND o.geo_max_y_m > e.geo_min_y_m "
                  "| {entity_key: o.uid, global_id: o.GlobalId, source_tag: o.source_tag}] AS openings_under_space, "
                  "true AS derived "
                  f"ORDER BY space.source_tag, space_storey, space.name LIMIT {limit + 1}")
        rows = self._run(cypher, **params)
        msg = None
        if not rows:
            msg = ("No UNDER relation matches: either no slab lies under the selected spaces within the build "
                   "tolerance, no spaces are modelled, or the slab filters exclude them.")
        return ToolOutput("get_overlapping_slabs", args, records=_clean(rows[:limit]), cypher=cypher, derived=True,
                          truncated=len(rows) > limit, message=msg,
                          meta={"derived_note": _DERIVED_NOTE,
                                "overlap_basis": "axis-aligned bounding boxes; overlap is an upper bound",
                                "top_offset_basis": "bbox top face minus storey placement z"})

    def compare_slabs_across_models(self, args: dict) -> ToolOutput:
        a, b = args.get("source_tag_a"), args.get("source_tag_b")
        if not a or not b or a == b:
            raise ToolError("Give two different source tags: source_tag_a and source_tag_b.")
        parts_a, params = self._where({"ifc_class": "IfcSlab", "storey_name_contains_all": args.get("storey_name_contains_all")}, "sa")
        only = args.get("only_differences", True)
        limit = self._limit(args, 200)
        params.update(a=a, b=b, ztol=SLAB_PAIRING_Z_TOLERANCE_M, tol=GEOMETRY_ZERO_TOLERANCE_CM)
        cypher = ("MATCH (sa:IfcSlab {source_tag: $a}) WHERE sa.geo_status = 'ok' "
                  + "".join(f"AND {p} " for p in parts_a) +
                  "MATCH (sb:IfcSlab {source_tag: $b}) WHERE sb.geo_status = 'ok' "
                  "AND abs(sa.geo_max_z_m - sb.geo_max_z_m) <= $ztol "
                  "AND sa.geo_min_x_m < sb.geo_max_x_m AND sa.geo_max_x_m > sb.geo_min_x_m "
                  "AND sa.geo_min_y_m < sb.geo_max_y_m AND sa.geo_max_y_m > sb.geo_min_y_m "
                  "WITH sa, sb, round(sa.geo_dz_m * 100, 1) AS ta, round(sb.geo_dz_m * 100, 1) AS tb, "
                  "round((sa.geo_max_z_m - sb.geo_max_z_m) * 100, 1) AS dtop "
                  "WITH sa, sb, ta, tb, dtop, abs(ta - tb) > $tol AS thickness_differs, abs(dtop) > $tol AS top_differs "
                  + ("WHERE thickness_differs OR top_differs " if only else "") +
                  f"RETURN {_ent('sa')} AS slab_a, {_storey_of('sa')} AS storey_a, ta AS bbox_thickness_cm_a, "
                  f"{_ent('sb')} AS slab_b, {_storey_of('sb')} AS storey_b, tb AS bbox_thickness_cm_b, "
                  "dtop AS top_level_difference_cm, thickness_differs, top_differs, true AS derived "
                  f"ORDER BY storey_a LIMIT {limit + 1}")
        rows = self._run(cypher, **params)
        return ToolOutput("compare_slabs_across_models", args, records=_clean(rows[:limit]), cypher=cypher, derived=True,
                          truncated=len(rows) > limit,
                          message=None if rows else f"No {'differing ' if only else ''}slab pairs between {a} and {b}.",
                          meta={"derived_note": _DERIVED_NOTE,
                                "pairing": "XY bbox overlap and top faces within SLAB_PAIRING_Z_TOLERANCE_M",
                                "SLAB_PAIRING_Z_TOLERANCE_M": SLAB_PAIRING_Z_TOLERANCE_M,
                                "GEOMETRY_ZERO_TOLERANCE_CM": GEOMETRY_ZERO_TOLERANCE_CM,
                                "values_are_per_source_model": "slab_a from source_tag_a, slab_b from source_tag_b; neither is preferred"})


def c4_schema_context(driver: Driver, database: str) -> str:
    """Schema text for generated Cypher on a C4 graph: live labels / relationships
    with counts, marking derived relationships. IFC-only by construction."""
    with driver.session(database=database,
                        notifications_min_severity=neo4j.NotificationMinimumSeverity.OFF) as s:
        classes = s.run("MATCH (e:IfcNode) WHERE e.ifc_class STARTS WITH 'Ifc' AND NOT (e:Pset OR e:Property) "
                        "RETURN e.ifc_class AS c, collect(DISTINCT e.source_tag) AS tags, count(*) AS n "
                        "ORDER BY n DESC").data()
        rels = s.run("MATCH (a)-[r]->(b) WITH type(r) AS t, coalesce(r.derived, false) AS d, "
                     "a.ifc_class AS ac, b.ifc_class AS bc, count(*) AS n "
                     "RETURN t, d, ac, bc, n ORDER BY t, n DESC").data()
        tags = s.run("MATCH (m:SourceModel) RETURN m.source_tag AS t, m.file_name AS f, "
                     "m.length_unit_to_m AS u ORDER BY t").data()
    lines = ["C4 IFC graph (IFC content only). Every node has labels :IfcNode:<IfcClass>.",
             "Node key: uid = '<source_tag>:<GlobalId>'. GlobalId is NOT unique across source models.",
             "Source models: " + "; ".join(f"{t['t']} = {t['f']} (length unit {t['u']} m)" for t in tags),
             "\nIFC classes (count, source_tag):"]
    lines += [f"- {c['c']}: {c['n']} {c['tags']}" for c in classes]
    lines.append("\nRelationship types (derived=true means computed from geometry, not IFC-authored):")
    lines += [f"- (:{r['ac']})-[:{r['t']}{' {derived:true}' if r['d'] else ''}]->(:{r['bc']}) x{r['n']}" for r in rels[:120]]
    lines.append(
        "\nCommon node properties: uid, GlobalId, ifc_class, source_tag, Name, LongName, ObjectType, "
        "PredefinedType, Elevation/Elevation_m (storeys), OverallWidth/OverallHeight (doors), "
        "placement (point, metres), geo_min_x_m..geo_max_z_m, geo_dx_m/geo_dy_m/geo_dz_m, geo_center, "
        "geo_status, drv_top_offset_from_storey_cm / drv_bottom_offset_from_storey_cm (derived).\n"
        "Conventions: (:IfcBuildingStorey)-[:AGGREGATES]->(:IfcSpace)-[:CONTAINS]->(element); "
        "(:IfcBuildingStorey)-[:CONTAINS]->(element); (x)-[:HAS_PSET]->(:Pset {Name})-[:HAS_PROP]->"
        "(:Property {Name, NominalValue, value_type}); (x)-[:OF_TYPE]->(:Type) carries the type Name; "
        "(:IfcOpeningElement)-[:VOIDS]->(element). Always return uid and source_tag for entities."
    )
    return "\n".join(lines)
