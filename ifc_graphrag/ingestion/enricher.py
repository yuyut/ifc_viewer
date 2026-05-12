from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Any, Optional


ATTRIBUTE_SCHEMA: dict[str, type] = {
    "material":          str,
    "is_external":       bool,
    "is_load_bearing":   bool,
    "fire_rating":       str,
    "reference_type":    str,
    "shape":             str,
    "thickness_mm":      float,
    "section_width_mm":  float,
    "section_depth_mm":  float,
    "width_mm":          float,
    "height_mm":         float,
    "slope":             float,
    "pitch_angle":       float,
    "number_of_risers":  float,
    "number_of_treads":  float,
    "riser_height_mm":   float,
    "tread_length_mm":   float,
}

_THICKNESS_TYPES = frozenset({
    "IfcWall", "IfcWallStandardCase", "IfcSlab", "IfcRoof", "IfcCovering",
})
_SECTION_TYPES = frozenset({
    "IfcBeam", "IfcColumn", "IfcMember",
})
_OPENING_TYPES = frozenset({
    "IfcDoor", "IfcWindow",
})

_EXTERNAL_RELEVANT_TYPES = frozenset({
    "IfcWall", "IfcWallStandardCase", "IfcSlab", "IfcRoof",
    "IfcDoor", "IfcWindow", "IfcCovering",
})

RELEVANT_ATTRIBUTES_BY_CLASS: dict[str, frozenset[str]] = {
    "IfcWall":             frozenset({"material", "is_external", "is_load_bearing", "thickness_mm", "fire_rating", "reference_type"}),
    "IfcWallStandardCase": frozenset({"material", "is_external", "is_load_bearing", "thickness_mm", "fire_rating", "reference_type"}),
    "IfcBeam":             frozenset({"material", "shape", "section_width_mm", "section_depth_mm", "is_load_bearing", "reference_type"}),
    "IfcColumn":           frozenset({"material", "shape", "section_width_mm", "section_depth_mm", "is_load_bearing", "reference_type"}),
    "IfcSlab":             frozenset({"material", "is_external", "thickness_mm", "slope", "reference_type"}),
    "IfcDoor":             frozenset({"material", "is_external", "width_mm", "height_mm", "fire_rating", "reference_type"}),
    "IfcWindow":           frozenset({"material", "is_external", "width_mm", "height_mm", "reference_type"}),
    "IfcRoof":             frozenset({"material", "is_external", "slope", "pitch_angle", "reference_type"}),
    "IfcStair":            frozenset({"material", "number_of_risers", "number_of_treads", "riser_height_mm", "tread_length_mm"}),
    "IfcRailing":          frozenset({"material", "height_mm", "reference_type"}),
}

# Order matters: more-specific rules are checked before generic ones so that
# "現場澆注" (cast-in-place) is matched before the generic "混凝土" (concrete),
# and "鋼筋混凝土" is matched before single-character "鋼".
_MATERIAL_RULES: list[tuple[list[str], str, float]] = [
    (["現場澆注", "cast-in-place", "cast in place"],      "cast_in_place_concrete", 0.88),
    (["RC", "鋼筋混凝土", "reinforced concrete"],          "reinforced_concrete",    0.82),
    (["混凝土", "concrete", "beton"],                     "concrete",               0.82),
    (["輕隔間", "輕鋼架", "light partition"],               "light_partition",        0.88),
    (["玻璃", "glass"],                                   "glass",                  0.88),
    (["灰漿", "mortar", "砂漿"],                          "mortar",                 0.88),
    # Use specific terms to avoid false matches inside compound words like 鋼筋混凝土
    (["型鋼", "鋼材", "steel"],                           "steel",                  0.82),
    (["木材", "timber", "wood"],                          "timber",                 0.82),
]

_EXTERNAL_KEYWORDS = ["外牆", "外部", "external", "exterior"]
_INTERNAL_KEYWORDS = ["內牆", "內部", "輕隔間", "internal", "interior"]

_SHAPE_RULES: list[tuple[list[str], str]] = [
    (["矩形", "rectangular", "矩形梁", "矩形-柱"], "rectangular"),
    (["圓形", "circular", "round", "圓柱"],        "circular"),
    (["L型", "L-shape"],                           "L_shape"),
    (["T型", "T-shape"],                           "T_shape"),
]

_PSET_BOOL_PROPS: dict[str, str] = {
    "IsExternal":  "is_external",
    "LoadBearing": "is_load_bearing",
}
_PSET_FLOAT_PROPS: dict[str, str] = {
    "Slope":          "slope",
    "PitchAngle":     "pitch_angle",
    "NumberOfRiser":  "number_of_risers",
    "NumberOfTreads": "number_of_treads",
    "RiserHeight":    "riser_height_mm",
    "TreadLength":    "tread_length_mm",
}


@dataclass
class Candidate:
    attribute: str
    value: Any
    confidence: float
    source: str


@dataclass
class EnrichmentResult:
    neo4j_props: dict
    candidates: list[dict]
    conflicts: dict[str, bool]


class SemanticEnricher:
    """
    Converts raw IFC element dicts into normalized semantic attributes
    with confidence scores and provenance.

    Layered pipeline:
        1. IFC explicit properties / material nodes  (conf 0.90–1.0)
        2. Regex dimension extraction                 (conf 0.85)
        3. Keyword normalization                     (conf 0.75–0.88)
    """

    def enrich(self, element: dict) -> EnrichmentResult:
        ev = self._collect_evidence(element)
        candidates: list[Candidate] = []
        candidates.extend(self._layer1_ifc_explicit(ev))
        candidates.extend(self._layer2_regex(ev))
        candidates.extend(self._layer3_keywords(ev))
        merged = self._merge(candidates)
        conflicts = self._detect_conflicts(candidates)
        props = self._to_neo4j_props(merged, conflicts)
        return EnrichmentResult(
            neo4j_props=props,
            candidates=[asdict(c) for c in candidates],
            conflicts=conflicts,
        )

    def _collect_evidence(self, element: dict) -> dict:
        name        = (element.get("name")           or "").strip()
        ifc_type    = (element.get("ifc_type")       or "")
        predefined  = (element.get("predefined_type") or "").strip()
        type_name   = (element.get("type_name")      or "").strip()
        object_type = (element.get("object_type")    or "").strip()
        description = (element.get("description")    or "").strip()
        tag         = (element.get("tag")            or "").strip()

        material_names: list[str] = []
        material_set_names: list[str] = []
        layer_thicknesses: list[float] = []
        for mat in element.get("materials") or []:
            mname = (mat.get("name") or "").strip()
            if mname and mname.lower() not in {"<unnamed>", "unnamed", ""}:
                material_names.append(mname)
            sname = (mat.get("set_name") or "").strip()
            if sname:
                material_set_names.append(sname)
            t = mat.get("thickness")
            if isinstance(t, (int, float)) and t > 0:
                layer_thicknesses.append(float(t))

        property_values: dict[str, Any] = {
            p["name"]: p.get("value")
            for p in (element.get("properties") or [])
            if p.get("name")
        }
        quantity_values: dict[str, Any] = {
            q["name"]: q.get("value")
            for q in (element.get("quantities") or [])
            if q.get("name")
        }

        reference = str(property_values.get("Reference") or "").strip()

        # Priority-ordered text evidence: element name → set names → pset.Reference
        # → type_name → object_type → description → tag → predefined_type
        all_text: list[tuple[str, str]] = []
        for text, label in [
            (name,        "name"),
            (reference,   "reference"),
            (type_name,   "type_name"),
            (object_type, "object_type"),
            (description, "description"),
            (tag,         "tag"),
            (predefined,  "predefined_type"),
        ]:
            if text:
                all_text.append((text, label))
        for s in material_set_names:
            all_text.append((s, "set_name"))

        return {
            "ifc_type":           ifc_type,
            "material_names":     material_names,
            "layer_thicknesses":  layer_thicknesses,
            "property_values":    property_values,
            "quantity_values":    quantity_values,
            "all_text":           all_text,
        }

    def _layer1_ifc_explicit(self, ev: dict) -> list[Candidate]:
        out: list[Candidate] = []
        props    = ev["property_values"]
        ifc_type = ev["ifc_type"]

        for pname, attr in _PSET_BOOL_PROPS.items():
            if pname in props and props[pname] is not None:
                if pname == "IsExternal" and ifc_type not in _EXTERNAL_RELEVANT_TYPES:
                    continue
                b = self._to_bool(props[pname])
                if b is not None:
                    out.append(Candidate(attr, b, 1.0, f"pset:{pname}"))

        for pname, attr in _PSET_FLOAT_PROPS.items():
            if pname in props and props[pname] is not None:
                try:
                    out.append(Candidate(attr, float(props[pname]), 1.0, f"pset:{pname}"))
                except (TypeError, ValueError):
                    pass

        fr = str(props.get("FireRating") or "").strip()
        if fr:
            out.append(Candidate("fire_rating", fr, 1.0, "pset:FireRating"))

        ref = str(props.get("Reference") or "").strip()
        if ref:
            out.append(Candidate("reference_type", ref, 0.95, "pset:Reference"))

        for mname in ev["material_names"]:
            norm = self._normalize_material(mname)
            if norm:
                out.append(Candidate("material", norm, 0.90, "ifc:material_node"))

        if ev["layer_thicknesses"] and ifc_type in _THICKNESS_TYPES:
            total = sum(ev["layer_thicknesses"])
            mm = self._dimension_to_mm(total)
            if mm > 0:
                out.append(Candidate("thickness_mm", mm, 0.90, "ifc:layer_thickness"))

        return out

    def _layer2_regex(self, ev: dict) -> list[Candidate]:
        out: list[Candidate] = []
        ifc_type = ev["ifc_type"]

        for text, label in ev["all_text"]:
            src = f"regex:{label}"

            if ifc_type in _THICKNESS_TYPES:
                for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(cm|mm)", text, re.IGNORECASE):
                    val = float(m.group(1))
                    mm = val * 10 if m.group(2).lower() == "cm" else val
                    out.append(Candidate("thickness_mm", mm, 0.85, src))

            elif ifc_type in _SECTION_TYPES:
                m = re.search(r"(\d+(?:\.\d+)?)\s*[xX×]\s*(\d+(?:\.\d+)?)", text)
                if m:
                    w = self._dimension_to_mm(float(m.group(1)))
                    d = self._dimension_to_mm(float(m.group(2)))
                    out.append(Candidate("section_width_mm", w, 0.85, src))
                    out.append(Candidate("section_depth_mm", d, 0.85, src))

            elif ifc_type in _OPENING_TYPES:
                m = re.search(r"(\d+(?:\.\d+)?)\s*[xX×]\s*(\d+(?:\.\d+)?)", text)
                if m:
                    w = self._dimension_to_mm(float(m.group(1)))
                    h = self._dimension_to_mm(float(m.group(2)))
                    out.append(Candidate("width_mm",  w, 0.85, src))
                    out.append(Candidate("height_mm", h, 0.85, src))

        return out

    def _layer3_keywords(self, ev: dict) -> list[Candidate]:
        out: list[Candidate] = []
        all_text = ev["all_text"]

        def _search(keyword: str) -> Optional[str]:
            for text, label in all_text:
                if keyword.lower() in text.lower():
                    return label
            return None

        for keywords, norm_value, conf in _MATERIAL_RULES:
            for kw in keywords:
                label = _search(kw)
                if label:
                    out.append(Candidate("material", norm_value, conf, f"keyword:{label}"))
                    break

        for kw in _EXTERNAL_KEYWORDS:
            label = _search(kw)
            if label:
                out.append(Candidate("is_external", True, 0.75, f"keyword:{label}"))
                break
        for kw in _INTERNAL_KEYWORDS:
            label = _search(kw)
            if label:
                out.append(Candidate("is_external", False, 0.75, f"keyword:{label}"))
                break

        for keywords, shape in _SHAPE_RULES:
            for kw in keywords:
                label = _search(kw)
                if label:
                    out.append(Candidate("shape", shape, 0.80, f"keyword:{label}"))
                    break

        return out

    def _merge(self, candidates: list[Candidate]) -> dict[str, Candidate]:
        merged: dict[str, Candidate] = {}
        for c in candidates:
            existing = merged.get(c.attribute)
            if existing is None or c.confidence > existing.confidence:
                merged[c.attribute] = c
        return merged

    def _detect_conflicts(self, candidates: list[Candidate]) -> dict[str, bool]:
        """
        An attribute has a conflict when two or more candidates disagree on value.
        Useful for data quality flagging (e.g. pset says IsExternal=False but name says 外牆).
        """
        values_by_attr: dict[str, set] = {}
        for c in candidates:
            values_by_attr.setdefault(c.attribute, set()).add(
                str(c.value).lower() if isinstance(c.value, str) else c.value
            )
        return {attr: len(vals) > 1 for attr, vals in values_by_attr.items()}

    def _to_neo4j_props(self, merged: dict[str, Candidate], conflicts: dict[str, bool]) -> dict:
        props: dict[str, Any] = {}
        for attr, c in merged.items():
            props[f"sem_{attr}"]      = c.value
            props[f"sem_{attr}_conf"] = round(c.confidence, 2)
            props[f"sem_{attr}_src"]  = c.source
            if conflicts.get(attr):
                props[f"sem_{attr}_conflict"] = True
        return props

    def _to_bool(self, value: Any) -> Optional[bool]:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            v = value.strip().lower()
            if v in {"true", "1", "yes", "y", "t"}:
                return True
            if v in {"false", "0", "no", "n", "f"}:
                return False
        return None

    def _dimension_to_mm(self, value: float) -> float:
        """
        Heuristic unit inference for unlabelled dimension numbers.
            < 10    → metres  (multiply × 1000)
            10–500  → cm      (multiply × 10)
            > 500   → mm      (use as-is)
        Values with explicit unit suffixes (cm/mm) bypass this helper.
        """
        if value <= 0:
            return 0.0
        if value < 10:
            return value * 1000
        if value <= 500:
            return value * 10
        return value

    def _normalize_material(self, name: str) -> Optional[str]:
        lower = name.lower()
        for keywords, norm_value, _ in _MATERIAL_RULES:
            for kw in keywords:
                if kw.lower() in lower:
                    return norm_value
        return None


if __name__ == "__main__":
    from ifc_graphrag.ingestion.parser import IFCParser

    parser = IFCParser("data\\FG_Y26_AR.ifc")
    elements = parser.parse_elements()
    enricher = SemanticEnricher()

    print(f"Enriching {len(elements)} elements...\n")

    for element in elements[:20]:
        result = enricher.enrich(element)
        if result.neo4j_props:
            print(f"{element['ifc_type']}  {element.get('name', '')[:60]}")
            for k, v in result.neo4j_props.items():
                if k.endswith("_conf") or k.endswith("_src") or k.endswith("_conflict"):
                    continue
                conf     = result.neo4j_props.get(f"{k}_conf", "?")
                src      = result.neo4j_props.get(f"{k}_src",  "?")
                conflict = " CONFLICT" if result.neo4j_props.get(f"{k}_conflict") else ""
                print(f"  {k:30s} = {str(v):30s}  [{conf}] {src}{conflict}")
            print()
