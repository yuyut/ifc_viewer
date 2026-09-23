"""
IFC -> graph records for the C4 condition (IFC graph + general engineering
knowledge). One IFC entity becomes one node; one IFC relationship becomes one
edge. Nothing here interprets the model: no name-based classification, no
pattern / ground-truth thresholds, and known data defects (London geo-reference,
duplicated site/building names, missing geometry) are carried into the graph
as-is, because detecting them is part of what the experiment measures.

The only values that are not literal IFC attributes are:
  - `*_m` twins of length attributes, converted with the file's IfcUnitAssignment
  - `placement` (world ObjectPlacement origin) and `geo_*` bounding boxes, both
    in metres, computed with IfcOpenShell (ifcopenshell.geom / util.placement)
  - `ref_latitude_deg` / `ref_longitude_deg`, decimal forms of IfcSite's
    compound angles
Everything computed is named so it cannot be mistaken for authored data.

Node key: `uid = "<source_tag>:<GlobalId>"`. GlobalId alone is NOT unique across
the federated delivery -- the two structural files reuse the same IfcSite and
IfcBuildingStorey GlobalIds -- so merging on GlobalId would fuse building A and
building B.
"""

from __future__ import annotations

import hashlib
import multiprocessing
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.placement
import ifcopenshell.util.unit

SOURCE_TAG_RE = re.compile(r"^[A-Za-z0-9_-]+$")

# Direct IFC attributes copied onto every node when present.
SCALAR_ATTRS = [
    "Name", "Description", "ObjectType", "LongName", "Tag", "PredefinedType",
    "CompositionType", "ElementType", "ApplicableOccurrence",
    "OperationType", "UserDefinedOperationType", "PartitioningType",
    "FlowDirection", "SystemType", "LandTitleNumber",
]
# Direct IFC attributes that are lengths: stored raw and as a `<attr>_m` twin.
LENGTH_ATTRS = [
    "Elevation", "OverallWidth", "OverallHeight", "ElevationOfRefHeight",
    "ElevationOfTerrain", "RefElevation",
]

QUANTITY_VALUE_ATTR = {
    "IfcQuantityLength": "LengthValue",
    "IfcQuantityArea": "AreaValue",
    "IfcQuantityVolume": "VolumeValue",
    "IfcQuantityCount": "CountValue",
    "IfcQuantityWeight": "WeightValue",
    "IfcQuantityTime": "TimeValue",
    "IfcQuantityNumber": "NumberValue",
}


@dataclass
class GraphRecords:
    source_tag: str
    nodes: dict[str, list[dict]] = field(default_factory=dict)  # label-set key -> rows
    rels: dict[str, list[dict]] = field(default_factory=dict)   # rel type -> rows
    stats: dict[str, int] = field(default_factory=dict)

    def add_node(self, labels: tuple[str, ...], props: dict) -> None:
        self.nodes.setdefault(":".join(labels), []).append(props)

    def add_rel(self, rel_type: str, start: str, end: str, props: dict | None = None) -> None:
        self.rels.setdefault(rel_type, []).append({"start": start, "end": end, "props": props or {}})

    def bump(self, key: str, n: int = 1) -> None:
        self.stats[key] = self.stats.get(key, 0) + n


def _neo4j_value(v):
    """Coerces an IFC value into something Neo4j can store as a property."""
    if v is None:
        return None
    if isinstance(v, ifcopenshell.entity_instance):
        return _neo4j_value(v.wrappedValue) if hasattr(v, "wrappedValue") else str(v)
    if isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (tuple, list)):
        items = [_neo4j_value(x) for x in v]
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in items):
            return items
        if all(isinstance(x, str) for x in items):
            return items
        return [str(x) for x in items]
    return str(v)


def _compound_angle_to_deg(value) -> float | None:
    """IfcCompoundPlaneAngleMeasure (deg, min, sec, millionth-sec) -> decimal degrees."""
    if not value:
        return None
    parts = list(value) + [0] * (4 - len(value))
    d, m, s, us = parts[:4]
    return d + m / 60 + s / 3600 + us / 3.6e9


class _Extractor:
    def __init__(self, ifc_path: str, source_tag: str, with_geometry: bool = True):
        if not SOURCE_TAG_RE.match(source_tag):
            raise ValueError(f"source tag must match {SOURCE_TAG_RE.pattern}: {source_tag!r}")
        self.path = Path(ifc_path)
        self.tag = source_tag
        self.with_geometry = with_geometry
        self.f = ifcopenshell.open(str(self.path))
        self.scale = ifcopenshell.util.unit.calculate_unit_scale(self.f)  # model length unit -> metre
        self.rec = GraphRecords(source_tag)
        self._uid_by_entity: dict[int, str] = {}  # step id -> uid
        self._seen_uids: set[str] = set()

    # -- keys -----------------------------------------------------------------

    def uid(self, entity) -> str:
        """Stable key for an entity. Rooted entities use GlobalId; entities
        without one (materials, properties, classification refs) use their
        STEP id, which is stable for a given file."""
        eid = entity.id()
        if eid in self._uid_by_entity:
            return self._uid_by_entity[eid]
        gid = getattr(entity, "GlobalId", None)
        key = f"{self.tag}:{gid}" if gid else f"{self.tag}:#{eid}"
        if key in self._seen_uids:
            # Duplicate GlobalId inside one file: keep both, flag it.
            self.rec.bump("duplicate_globalid_in_file")
            key = f"{key}#{eid}"
        self._seen_uids.add(key)
        self._uid_by_entity[eid] = key
        return key

    def base_props(self, entity) -> dict:
        props = {
            "uid": self.uid(entity),
            "ifc_class": entity.is_a(),
            "step_id": entity.id(),
            "source_tag": self.tag,
        }
        gid = getattr(entity, "GlobalId", None)
        if gid:
            props["GlobalId"] = gid
        info = entity.get_info(include_identifier=False, recursive=False)
        for attr in SCALAR_ATTRS:
            v = info.get(attr)
            if v is not None and not isinstance(v, ifcopenshell.entity_instance):
                props[attr] = _neo4j_value(v)
        for attr in LENGTH_ATTRS:
            v = info.get(attr)
            if isinstance(v, (int, float)):
                props[attr] = v
                props[f"{attr}_m"] = v * self.scale
        return props

    # -- nodes ----------------------------------------------------------------

    def source_model_node(self) -> str:
        header = self.f.header
        view = [str(x) for x in (header.file_description.description or [])]
        props = {
            "uid": f"{self.tag}:__model__",
            "source_tag": self.tag,
            "file_name": self.path.name,
            "file_size_bytes": self.path.stat().st_size,
            "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
            "schema": self.f.schema,
            "view_definition": view,
            "originating_system": header.file_name.originating_system or "",
            "preprocessor_version": header.file_name.preprocessor_version or "",
            "time_stamp": header.file_name.time_stamp or "",
            "length_unit_to_m": self.scale,
            "entity_count": len(list(self.f)),
        }
        self.rec.add_node(("IfcNode", "SourceModel"), props)
        return props["uid"]

    def product_nodes(self) -> None:
        geo = self._geometry() if self.with_geometry else {}
        for obj in self.f.by_type("IfcObjectDefinition"):
            if obj.is_a("IfcTypeObject"):
                continue  # emitted by type_nodes()
            props = self.base_props(obj)
            if obj.is_a("IfcSite"):
                props["RefLatitude"] = _neo4j_value(obj.RefLatitude)
                props["RefLongitude"] = _neo4j_value(obj.RefLongitude)
                props["ref_latitude_deg"] = _compound_angle_to_deg(obj.RefLatitude)
                props["ref_longitude_deg"] = _compound_angle_to_deg(obj.RefLongitude)
            if obj.is_a("IfcGrid"):
                for side in ("UAxes", "VAxes", "WAxes"):
                    axes = getattr(obj, side, None) or []
                    props[f"{side}_tags"] = [a.AxisTag or "" for a in axes]
            placement = getattr(obj, "ObjectPlacement", None)
            if placement is not None:
                try:
                    m = ifcopenshell.util.placement.get_local_placement(placement)
                    props["placement"] = tuple(float(c) * self.scale for c in m[:3, 3])
                except Exception:
                    props["placement_status"] = "failed"
            if obj.is_a("IfcProduct"):
                if getattr(obj, "Representation", None) is None:
                    props["geo_status"] = "no_representation"
                elif self.with_geometry:
                    props.update(geo.get(obj.id(), {"geo_status": "failed"}))
                else:
                    props["geo_status"] = "not_computed"
            labels = ("IfcNode", obj.is_a())
            self.rec.add_node(labels, props)
            self.rec.bump(f"node:{obj.is_a()}")

    def type_nodes(self) -> None:
        for t in self.f.by_type("IfcTypeObject"):
            props = self.base_props(t)
            self.rec.add_node(("IfcNode", "Type", t.is_a()), props)
            self.rec.bump(f"node:{t.is_a()}")
            for pdef in t.HasPropertySets or []:
                self._pset(pdef, owner_uid=props["uid"])

    def _geometry(self) -> dict[int, dict]:
        """World-space axis-aligned bounding box per product, in metres."""
        settings = ifcopenshell.geom.settings()
        settings.set("use-world-coords", True)
        settings.set("disable-opening-subtractions", True)
        products = [p for p in self.f.by_type("IfcProduct") if getattr(p, "Representation", None) is not None]
        out: dict[int, dict] = {}
        if not products:
            return out
        it = ifcopenshell.geom.iterator(settings, self.f, max(1, multiprocessing.cpu_count() - 1), include=products)
        if it.initialize():
            while True:
                shape = it.get()
                verts = np.asarray(shape.geometry.verts, dtype=float).reshape(-1, 3)
                if len(verts):
                    lo, hi = verts.min(axis=0), verts.max(axis=0)
                    out[shape.id] = {
                        "geo_status": "ok",
                        "geo_min_x_m": float(lo[0]), "geo_min_y_m": float(lo[1]), "geo_min_z_m": float(lo[2]),
                        "geo_max_x_m": float(hi[0]), "geo_max_y_m": float(hi[1]), "geo_max_z_m": float(hi[2]),
                        "geo_dx_m": float(hi[0] - lo[0]), "geo_dy_m": float(hi[1] - lo[1]),
                        "geo_dz_m": float(hi[2] - lo[2]),
                        "geo_center": tuple(float(c) for c in (lo + hi) / 2),
                    }
                else:
                    out[shape.id] = {"geo_status": "empty"}
                if not it.next():
                    break
        # The iterator silently skips products whose geometry fails to build
        # (e.g. Revit shape-edited slabs); leave those as geo_status=failed.
        return out

    # -- property sets ----------------------------------------------------------

    def _pset(self, pdef, owner_uid: str) -> None:
        if not (pdef.is_a("IfcPropertySet") or pdef.is_a("IfcElementQuantity")):
            return
        if pdef.id() in self._emitted:
            self.rec.add_rel("HAS_PSET", owner_uid, self.uid(pdef))
            return
        self._emitted.add(pdef.id())
        props = self.base_props(pdef)
        pset_uid = props["uid"]
        self.rec.add_node(("IfcNode", "Pset"), props)
        self.rec.bump(f"node:{pdef.is_a()}")
        self.rec.add_rel("HAS_PSET", owner_uid, pset_uid)
        items = pdef.HasProperties if pdef.is_a("IfcPropertySet") else pdef.Quantities
        for item in items or []:
            self._property(item, pset_uid)

    def _property(self, item, pset_uid: str) -> None:
        p = {
            "uid": f"{pset_uid}/{item.id()}",
            "ifc_class": item.is_a(),
            "source_tag": self.tag,
            "Name": item.Name,
        }
        cls = item.is_a()
        if cls == "IfcPropertySingleValue":
            if item.NominalValue is not None:
                p["NominalValue"] = _neo4j_value(item.NominalValue.wrappedValue)
                p["value_type"] = item.NominalValue.is_a()
        elif cls == "IfcPropertyEnumeratedValue":
            p["NominalValue"] = _neo4j_value([v.wrappedValue for v in item.EnumerationValues or []])
            p["value_type"] = "enumeration"
        elif cls == "IfcPropertyListValue":
            p["NominalValue"] = _neo4j_value([v.wrappedValue for v in item.ListValues or []])
            p["value_type"] = "list"
        elif cls == "IfcPropertyBoundedValue":
            for side in ("LowerBoundValue", "UpperBoundValue", "SetPointValue"):
                v = getattr(item, side)
                if v is not None:
                    p[side] = _neo4j_value(v.wrappedValue)
            p["value_type"] = "bounded"
        elif cls == "IfcPropertyReferenceValue":
            ref = item.PropertyReference
            p["NominalValue"] = str(ref.Name if ref is not None and hasattr(ref, "Name") else ref)
            p["value_type"] = "reference"
        elif cls in QUANTITY_VALUE_ATTR:
            p["NominalValue"] = _neo4j_value(getattr(item, QUANTITY_VALUE_ATTR[cls]))
            p["value_type"] = cls
        else:
            p["value_type"] = "unsupported"
        self.rec.add_node(("IfcNode", "Property"), p)
        self.rec.bump("node:Property")
        self.rec.add_rel("HAS_PROP", pset_uid, p["uid"])

    # -- relationships ------------------------------------------------------------

    def relationships(self) -> None:
        f, add, uid = self.f, self.rec.add_rel, self.uid

        for r in f.by_type("IfcRelAggregates"):
            for c in r.RelatedObjects:
                add("AGGREGATES", uid(r.RelatingObject), uid(c))
        for r in f.by_type("IfcRelNests"):
            for c in r.RelatedObjects:
                add("NESTS", uid(r.RelatingObject), uid(c))
        for r in f.by_type("IfcRelContainedInSpatialStructure"):
            for e in r.RelatedElements:
                add("CONTAINS", uid(r.RelatingStructure), uid(e))
        for r in f.by_type("IfcRelVoidsElement"):
            add("VOIDS", uid(r.RelatedOpeningElement), uid(r.RelatingBuildingElement))
        for r in f.by_type("IfcRelFillsElement"):
            add("FILLS", uid(r.RelatedBuildingElement), uid(r.RelatingOpeningElement))
        for r in f.by_type("IfcRelDefinesByType"):
            for o in r.RelatedObjects:
                add("OF_TYPE", uid(o), uid(r.RelatingType))
        for r in f.by_type("IfcRelDefinesByProperties"):
            defs = r.RelatingPropertyDefinition
            defs = defs if isinstance(defs, tuple) else (defs,)
            for o in r.RelatedObjects:
                for d in defs:
                    self._pset(d, uid(o))
        for r in f.by_type("IfcRelSpaceBoundary"):
            if r.RelatedBuildingElement is not None:
                add("BOUNDED_BY", uid(r.RelatingSpace), uid(r.RelatedBuildingElement),
                    {"PhysicalOrVirtualBoundary": r.PhysicalOrVirtualBoundary or "",
                     "InternalOrExternalBoundary": r.InternalOrExternalBoundary or ""})
        for r in f.by_type("IfcRelConnectsPortToElement"):
            add("PORT_OF", uid(r.RelatingPort), uid(r.RelatedElement))
        for r in f.by_type("IfcRelConnectsPorts"):
            add("CONNECTS_PORT", uid(r.RelatingPort), uid(r.RelatedPort))
        for r in f.by_type("IfcRelConnectsElements"):
            if r.RelatedElement is not None and r.RelatingElement is not None:
                add("CONNECTS", uid(r.RelatingElement), uid(r.RelatedElement), {"ifc_rel": r.is_a()})
        for r in f.by_type("IfcRelAssignsToGroup"):
            for o in r.RelatedObjects:
                add("IN_GROUP", uid(o), uid(r.RelatingGroup))
        for r in f.by_type("IfcRelAssociatesMaterial"):
            for mat in self._materials(r.RelatingMaterial):
                for o in r.RelatedObjects:
                    add("HAS_MATERIAL", uid(o), mat, {"via": r.RelatingMaterial.is_a()})
        for r in f.by_type("IfcRelAssociatesClassification"):
            ref = r.RelatingClassification
            ref_uid = uid(ref)
            if ref.id() not in self._emitted:
                self._emitted.add(ref.id())
                self.rec.add_node(("IfcNode", ref.is_a()), {
                    "uid": ref_uid, "ifc_class": ref.is_a(), "step_id": ref.id(), "source_tag": self.tag,
                    "Name": getattr(ref, "Name", None) or "",
                    "Identification": getattr(ref, "Identification", None) or "",
                    "Location": getattr(ref, "Location", None) or "",
                })
            for o in r.RelatedObjects:
                add("CLASSIFIED_AS", uid(o), ref_uid)

    def _materials(self, select) -> list[str]:
        """Resolves any IfcMaterialSelect to IfcMaterial node uids, emitting
        each material node once."""
        mats = []
        if select.is_a("IfcMaterial"):
            mats = [select]
        elif select.is_a("IfcMaterialLayerSetUsage"):
            mats = [l.Material for l in select.ForLayerSet.MaterialLayers if l.Material]
        elif select.is_a("IfcMaterialLayerSet"):
            mats = [l.Material for l in select.MaterialLayers if l.Material]
        elif select.is_a("IfcMaterialProfileSetUsage"):
            mats = [p.Material for p in select.ForProfileSet.MaterialProfiles if p.Material]
        elif select.is_a("IfcMaterialProfileSet"):
            mats = [p.Material for p in select.MaterialProfiles if p.Material]
        elif select.is_a("IfcMaterialConstituentSet"):
            mats = [c.Material for c in select.MaterialConstituents or [] if c.Material]
        elif select.is_a("IfcMaterialList"):
            mats = list(select.Materials)
        out = []
        for m in mats:
            if m.id() not in self._emitted:
                self._emitted.add(m.id())
                self.rec.add_node(("IfcNode", "IfcMaterial"), {
                    "uid": self.uid(m), "ifc_class": "IfcMaterial", "step_id": m.id(),
                    "source_tag": self.tag, "Name": m.Name or "", "Category": getattr(m, "Category", None) or "",
                })
            out.append(self.uid(m))
        return out

    def run(self) -> GraphRecords:
        self._emitted: set[int] = set()
        model_uid = self.source_model_node()
        self.product_nodes()
        self.type_nodes()
        self.relationships()
        for p in self.f.by_type("IfcProject"):
            self.rec.add_rel("HAS_PROJECT", model_uid, self.uid(p))
        # Pset nodes reached twice (shared by several objects) are emitted
        # once; duplicate HAS_PSET edges are removed here.
        seen = set()
        rows = []
        for r in self.rec.rels.get("HAS_PSET", []):
            k = (r["start"], r["end"])
            if k not in seen:
                seen.add(k)
                rows.append(r)
        self.rec.rels["HAS_PSET"] = rows
        for t, rows in self.rec.rels.items():
            self.rec.stats[f"rel:{t}"] = len(rows)
        return self.rec


def extract(ifc_path: str, source_tag: str, with_geometry: bool = True) -> GraphRecords:
    return _Extractor(ifc_path, source_tag, with_geometry).run()
