from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

from ifc_graphrag.ingestion.parser import IFCParser
from ifc_graphrag.constants import RELATIONSHIP_TYPES


ELEMENT_LABEL_MAP: dict[str, str] = {
    "wall": "Wall",
    "walls": "Wall",
    "slab": "Slab",
    "slabs": "Slab",
    "floor slab": "Slab",
    "roof slab": "Slab",
    "door": "Door",
    "doors": "Door",
    "window": "Window",
    "windows": "Window",
    "beam": "Beam",
    "beams": "Beam",
    "column": "Column",
    "columns": "Column",
    "pillar": "Column",
    "pillars": "Column",
    "room": "Space",
    "rooms": "Space",
    "space": "Space",
    "spaces": "Space",
    "floor": "Storey",
    "floors": "Storey",
    "level": "Storey",
    "levels": "Storey",
    "storey": "Storey",
    "storeys": "Storey",
    "story": "Storey",
    "stories": "Storey",
    "opening": "Opening",
    "openings": "Opening",
    "stair": "Stair",
    "stairs": "Stair",
    "staircase": "Stair",
    "staircases": "Stair",
    "railing": "Railing",
    "railings": "Railing",
    "handrail": "Railing",
    "handrails": "Railing",
    "roof": "Roof",
    "roofs": "Roof",
    "rooftop": "Roof",
    "covering": "Covering",
    "coverings": "Covering",
    "curtain wall": "CurtainWall",
    "curtain walls": "CurtainWall",
    "facade": "CurtainWall",
    "element": "Element",
    "elements": "Element",
    "component": "Element",
    "components": "Element",
    "object": "Element",
    "objects": "Element",
}

PROPERTY_MAPPINGS: list[dict] = [
    {
        "kind": "property",
        "terms": ["external", "outside", "exterior"],
        "property_name": "IsExternal",
        "expected_value": "true",
        "description": "External building element",
    },
    {
        "kind": "property",
        "terms": ["internal", "inside", "interior"],
        "property_name": "IsExternal",
        "expected_value": "false",
        "description": "Internal building element",
    },
    {
        "kind": "property",
        "terms": ["load-bearing", "load bearing", "loadbearing", "structural", "load-bearing wall", "bearing"],
        "property_name": "LoadBearing",
        "expected_value": "true",
        "description": "Load-bearing structural element",
    },
    {
        "kind": "property",
        "terms": ["non-load-bearing", "non load bearing", "non-structural", "non structural"],
        "property_name": "LoadBearing",
        "expected_value": "false",
        "description": "Non-load-bearing element",
    },
    {
        "kind": "property",
        "terms": ["fire rating", "fire resistance", "fire rated", "fire resistant", "fire protection"],
        "property_name": "FireRating",
        "expected_value": None,
        "description": "Fire rating classification",
    },
    {
        "kind": "property",
        "terms": ["acoustic rating", "acoustic", "sound insulation", "sound rating"],
        "property_name": "AcousticRating",
        "expected_value": None,
        "description": "Acoustic performance rating",
    },
    {
        "kind": "property",
        "terms": ["thermal transmittance", "u-value", "u value", "thermal"],
        "property_name": "ThermalTransmittance",
        "expected_value": None,
        "description": "Thermal transmittance (U-value)",
    },
]

QUANTITY_MAPPINGS: list[dict] = [
    {
        "kind": "quantity",
        "terms": ["floor area", "room area", "net floor area"],
        "quantity_names": ["NetFloorArea", "GrossFloorArea"],
        "description": "Floor area of a space or storey",
    },
    {
        "kind": "quantity",
        "terms": ["gross floor area"],
        "quantity_names": ["GrossFloorArea", "NetFloorArea"],
        "description": "Gross floor area",
    },
    {
        "kind": "quantity",
        "terms": ["wall area", "side area", "net side area"],
        "quantity_names": ["NetSideArea", "GrossSideArea"],
        "description": "Side area of a wall",
    },
    {
        "kind": "quantity",
        "terms": ["gross side area"],
        "quantity_names": ["GrossSideArea", "NetSideArea"],
        "description": "Gross side area of a wall",
    },
    {
        "kind": "quantity",
        "terms": ["area", "surface area"],
        "quantity_names": ["NetSideArea", "GrossSideArea", "NetFloorArea", "GrossFloorArea", "Area"],
        "description": "Generic area quantity",
    },
    {
        "kind": "quantity",
        "terms": ["volume", "net volume"],
        "quantity_names": ["NetVolume", "GrossVolume", "Volume"],
        "description": "Volume quantity",
    },
    {
        "kind": "quantity",
        "terms": ["gross volume"],
        "quantity_names": ["GrossVolume", "NetVolume"],
        "description": "Gross volume quantity",
    },
    {
        "kind": "quantity",
        "terms": ["length"],
        "quantity_names": ["Length"],
        "description": "Length quantity",
    },
    {
        "kind": "quantity",
        "terms": ["height", "elevation"],
        "quantity_names": ["Height"],
        "description": "Height quantity",
    },
    {
        "kind": "quantity",
        "terms": ["width"],
        "quantity_names": ["Width"],
        "description": "Width quantity",
    },
    {
        "kind": "quantity",
        "terms": ["thickness", "nominal thickness"],
        "quantity_names": ["Width", "Thickness", "NominalThickness"],
        "description": "Thickness quantity",
    },
    {
        "kind": "quantity",
        "terms": ["perimeter"],
        "quantity_names": ["Perimeter", "GrossPerimeter"],
        "description": "Perimeter quantity",
    },
]

MATERIAL_TERMS: list[str] = [
    "concrete", "brick", "timber", "wood", "glass", "steel",
    "gypsum", "insulation", "plaster", "aluminium", "aluminum",
    "ceramic", "stone", "masonry", "copper", "zinc",
    "polystyrene", "mineral wool", "rockwool", "render",
    "mortar", "polyurethane", "fibreglass", "fiberglass",
]

# Derived from IFCParser.CATEGORY_MAP so adding a type there automatically allows it here.
# The extra labels are graph-only nodes that aren't IFC element categories.
ALLOWED_LABELS: set[str] = set(IFCParser.CATEGORY_MAP.values()) | {
    "Element", "Storey", "Material", "Property", "Quantity",
}

ALLOWED_RELATIONSHIPS: set[str] = set(RELATIONSHIP_TYPES)

KNOWN_PROPERTY_NAMES: set[str] = {
    "IsExternal", "LoadBearing", "FireRating", "AcousticRating",
    "ThermalTransmittance", "Reference", "Status",
    "Compartmentation", "SurfaceSpreadOfFlame", "ThermalExpansionCoefficient",
}

KNOWN_QUANTITY_NAMES: set[str] = {
    "Length", "Width", "Height", "Thickness", "NominalThickness",
    "NetSideArea", "GrossSideArea", "NetFloorArea", "GrossFloorArea",
    "NetVolume", "GrossVolume", "NetWeight", "GrossWeight",
    "Area", "Volume", "Perimeter", "GrossPerimeter",
}

# Pre-computed lookups — built once at import time, not per call.
_PROPERTY_TERM_MAP: dict[str, dict] = {
    term: mapping for mapping in PROPERTY_MAPPINGS for term in mapping["terms"]
}
_QUANTITY_TERM_MAP: dict[str, dict] = {
    term: mapping for mapping in QUANTITY_MAPPINGS for term in mapping["terms"]
}
_PROPERTY_MAPPINGS_SORTED = sorted(
    PROPERTY_MAPPINGS, key=lambda m: max(len(t) for t in m["terms"]), reverse=True
)
_QUANTITY_MAPPINGS_SORTED = sorted(
    QUANTITY_MAPPINGS, key=lambda m: max(len(t) for t in m["terms"]), reverse=True
)


@dataclass(frozen=True)
class MatchSpan:
    kind: str
    term: str
    value: Any
    start: int
    end: int


@dataclass(frozen=True)
class QuestionAnalysis:
    """All components derived from parsing a question — computed in one pass."""
    labels: list[str]
    relevant_context: str


class SchemaDictionary:
    """Static semantic mappings between natural language terms and IFC/Neo4j concepts."""

    def normalize_text(self, text: str) -> str:
        return re.sub(r"\s+", " ", text.lower().strip())

    def _find_matches(self, text: str, terms: dict[str, Any], kind: str) -> list[MatchSpan]:
        normalized = self.normalize_text(text)
        matches: list[MatchSpan] = []
        for term, value in terms.items():
            for m in re.finditer(rf"\b{re.escape(term)}\b", normalized):
                matches.append(MatchSpan(kind=kind, term=term, value=value, start=m.start(), end=m.end()))
        return matches

    @staticmethod
    def _spans_overlap(a: MatchSpan, b: MatchSpan) -> bool:
        return a.start < b.end and b.start < a.end

    def find_element_labels(self, question: str) -> list[str]:
        normalized = self.normalize_text(question)
        element_matches = self._find_matches(normalized, ELEMENT_LABEL_MAP, kind="element")
        blocked = (
            self._find_matches(normalized, _PROPERTY_TERM_MAP, kind="property")
            + self._find_matches(normalized, _QUANTITY_TERM_MAP, kind="quantity")
        )
        valid = sorted(
            (m for m in element_matches if not any(self._spans_overlap(m, b) for b in blocked)),
            key=lambda m: (m.start, -len(m.term)),
        )
        labels: list[str] = []
        for match in valid:
            if match.value not in labels:
                labels.append(match.value)
        return labels

    def find_element_label(self, question: str) -> Optional[str]:
        labels = self.find_element_labels(question)
        return labels[0] if labels else None

    def find_property_mapping(self, question: str) -> Optional[dict]:
        normalized = self.normalize_text(question)
        for mapping in _PROPERTY_MAPPINGS_SORTED:
            for term in mapping["terms"]:
                if re.search(rf"\b{re.escape(term)}\b", normalized):
                    return mapping
        return None

    def find_quantity_mapping(self, question: str) -> Optional[dict]:
        normalized = self.normalize_text(question)
        for mapping in _QUANTITY_MAPPINGS_SORTED:
            for term in mapping["terms"]:
                if re.search(rf"\b{re.escape(term)}\b", normalized):
                    return mapping
        return None

    def find_material_terms(self, question: str) -> list[str]:
        normalized = self.normalize_text(question)
        return [t for t in MATERIAL_TERMS if re.search(rf"\b{re.escape(t)}\b", normalized)]

    def analyse_question(self, question: str) -> QuestionAnalysis:
        """Parse a question once and return all derived components."""
        labels = self.find_element_labels(question)
        prop = self.find_property_mapping(question)
        qty = self.find_quantity_mapping(question)
        materials = self.find_material_terms(question)
        context = self._build_relevant_context(
            label=labels[0] if labels else None,
            prop=prop,
            qty=qty,
            materials=materials,
        )
        return QuestionAnalysis(labels=labels, relevant_context=context)

    def get_relevant_context(self, question: str) -> str:
        return self.analyse_question(question).relevant_context

    def _build_relevant_context(
        self,
        label: Optional[str],
        prop: Optional[dict],
        qty: Optional[dict],
        materials: list[str],
    ) -> str:
        lines: list[str] = ["[Schema hints for this question]"]

        if label:
            lines.append(f"Element label: {label}")

        if prop:
            val_hint = f", expected value = {prop['expected_value']!r}" if prop["expected_value"] else ""
            lines.append(
                f"Property filter: Property.name = {prop['property_name']!r}{val_hint}"
                f"  # {prop['description']}"
            )
            lines.append(
                f"  Query pattern: MATCH (e:{label or 'Element'})-[:HAS_PROPERTY]->(p:Property)"
                f" WHERE toLower(p.name) = '{prop['property_name'].lower()}'"
                + (
                    f" AND toLower(toString(p.value)) = '{str(prop['expected_value']).lower()}'"
                    if prop["expected_value"] is not None
                    else ""
                )
            )

        if qty:
            names_lower = [n.lower() for n in qty["quantity_names"]]
            names_cypher = "[" + ", ".join(f"'{n}'" for n in names_lower) + "]"
            lines.append(
                f"Quantity filter: Quantity.name in {names_cypher}"
                f"  # {qty['description']}"
            )
            lines.append(
                f"  Query pattern: MATCH (e:{label or 'Element'})-[:HAS_QUANTITY]->(q:Quantity)"
                f" WHERE toLower(q.name) IN {names_cypher}"
            )

        if materials:
            lines.append(f"Material keywords detected: {', '.join(materials)}")
            lines.append("  IMPORTANT: Do NOT use the English term(s) above in the Cypher WHERE clause.")
            lines.append("  Check 'Available Material.name values' in the database schema context above.")
            lines.append(f"  Pick the names that semantically match '{', '.join(materials)}' (they may be in another language).")
            lines.append("  Use: WHERE m.name IN ['<actual-name-from-schema>', ...]")

        if not (prop or qty or materials):
            lines.append("No specific property/quantity/material filter detected.")

        lines += [
            "",
            "Relationship reference:",
            "  (Storey)-[:CONTAINS]->(Element)",
            "  (Element)-[:HAS_PROPERTY]->(Property)   # Property.name, Property.value",
            "  (Element)-[:HAS_QUANTITY]->(Quantity)   # Quantity.name, Quantity.value, Quantity.unit",
            "  (Element)-[:HAS_MATERIAL]->(Material)   # Material.name",
            "  (Element)-[:HAS_OPENING]->(Opening)",
            "  (Space)-[:BOUNDED_BY]->(Wall)",
        ]

        return "\n".join(lines)

    def get_all_allowed_labels(self) -> set[str]:
        return set(ALLOWED_LABELS)

    def get_all_allowed_relationships(self) -> set[str]:
        return set(ALLOWED_RELATIONSHIPS)

    def get_all_known_property_names(self) -> set[str]:
        return set(KNOWN_PROPERTY_NAMES)

    def get_all_known_quantity_names(self) -> set[str]:
        return set(KNOWN_QUANTITY_NAMES)


if __name__ == "__main__":
    sd = SchemaDictionary()

    questions = [
        "Which walls are external?",
        "What is the area of each space?",
        "Which load-bearing walls use concrete?",
        "How many doors are on each storey?",
        "What is the floor area of each space?",
    ]

    for q in questions:
        print(f"\nQuestion: {q}")
        print(sd.get_relevant_context(q))
        print("-" * 60)
