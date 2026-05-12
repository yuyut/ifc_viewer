from __future__ import annotations

from ifc_graphrag.ingestion.parser import IFCParser

# All Neo4j node labels that can appear in the graph.
# Element categories are derived from the parser and automatically added to both ELEMENT_LABELS and GRAPH_LABELS sets, so we only need to maintain the non-element labels here. This also
# allows it everywhere (validator, builder, loader, schema_dictionary).
ELEMENT_LABELS: frozenset[str] = frozenset(IFCParser.CATEGORY_MAP.values())

GRAPH_LABELS: frozenset[str] = ELEMENT_LABELS | frozenset({
    "GraphNode", "Element", "Storey", "Material", "Property", "Quantity",
})

RELATIONSHIP_TYPES: frozenset[str] = frozenset({
    "CONTAINS",
    "BOUNDED_BY",
    "CONNECTED_TO",
    "HAS_OPENING",
    "FILLS_OPENING",
    "HAS_MATERIAL",
    "HAS_PROPERTY",
    "HAS_QUANTITY",
})
