from datetime import datetime, timezone
from typing import Dict, List, Any, Optional, Set, Tuple
import re

from ifc_graphrag.ingestion.enricher import SemanticEnricher
from ifc_graphrag.ingestion.report import IngestionReport
from ifc_graphrag.constants import GRAPH_LABELS, RELATIONSHIP_TYPES


class IFCGraphBuilder:
    """Converts parsed IFC data into the node/relationship format Neo4jLoader expects."""

    # Elements that are subsets of the broader graph labels
    _ELEMENT_EXTRA_LABELS = GRAPH_LABELS - {"GraphNode", "Material", "Property", "Quantity"}

    def __init__(
        self,
        parsed_data: Dict[str, Any],
        enrich: bool = True,
        project_id: str = "DEFAULT",
        model_version: str = "UNVERSIONED",
        discipline: str = "",
        source_file: str = "",
        imported_at: Optional[str] = None,
    ):
        self.parsed_data = parsed_data
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.relationships: List[Dict[str, Any]] = []
        self.relationship_keys: Set[Tuple[str, str, str]] = set()
        self._enricher = SemanticEnricher() if enrich else None

        self.project_id = project_id
        self.model_version = model_version
        self.discipline = discipline
        self.source_file = source_file
        self.imported_at = imported_at or datetime.now(timezone.utc).isoformat()

        # global_id -> composite (project/version-scoped) node id, populated
        # while building Storey/Element nodes so relationships and
        # property/quantity nodes can be scoped to the same version.
        self._composite_ids: Dict[str, str] = {}

        self.report = IngestionReport(
            source_file=source_file,
            project_id=project_id,
            model_version=model_version,
            discipline=discipline,
        )

    def build(self) -> Dict[str, Any]:
        self._build_storeys()
        self._build_elements()
        self._build_material_relationships()
        self._build_property_nodes()
        self._build_quantity_nodes()
        self._build_ifc_relationships()

        self.report.objects_imported = sum(
            1 for n in self.nodes.values()
            if n["label"] in self._ELEMENT_EXTRA_LABELS and n["label"] != "Storey"
        )

        return {
            "nodes": list(self.nodes.values()),
            "relationships": self.relationships,
            "report": self.report,
        }

    def _composite_id(self, global_id: Optional[str]) -> Optional[str]:
        if not global_id:
            return None
        return f"{self.project_id}::{self.model_version}::{global_id}"

    def _provenance_props(self) -> Dict[str, Any]:
        return {
            "project_id": self.project_id,
            "model_version": self.model_version,
            "discipline": self.discipline,
            "source_file": self.source_file,
            "imported_at": self.imported_at,
            "is_current": True,
        }

    def _add_node(
        self,
        label: str,
        node_id: str,
        properties: Dict[str, Any],
        extra_labels: Optional[List[str]] = None,
    ):
        if not node_id:
            return

        label = self._clean_label(label)
        extra_labels = extra_labels or []

        clean_extra_labels = [
            self._clean_label(extra_label)
            for extra_label in extra_labels
            if extra_label
        ]

        clean_props = self._clean_properties(properties)

        if node_id not in self.nodes:
            self.nodes[node_id] = {
                "id": node_id,
                "label": label,
                "extra_labels": clean_extra_labels,
                "properties": clean_props,
            }
        else:
            existing = self.nodes[node_id]
            existing["properties"].update(clean_props)

            merged_labels = existing.get("extra_labels", []) + clean_extra_labels
            existing["extra_labels"] = list(dict.fromkeys(merged_labels))

            # Prefer specific labels over generic Element
            if existing.get("label") == "Element" and label != "Element":
                existing["label"] = label

    def _add_relationship(
        self,
        start_id: str,
        rel_type: str,
        end_id: str,
        properties: Optional[Dict[str, Any]] = None,
    ):
        if not start_id or not end_id:
            return

        rel_type = self._clean_rel_type(rel_type)

        if rel_type not in RELATIONSHIP_TYPES:
            return

        relationship_key = (start_id, rel_type, end_id)

        # Deduplicate — if you later need multiple relationships of the same type
        # between the same nodes, include rel properties in the key.
        if relationship_key in self.relationship_keys:
            return

        self.relationship_keys.add(relationship_key)

        self.relationships.append(
            {
                "start_id": start_id,
                "end_id": end_id,
                "type": rel_type,
                "properties": self._clean_properties(properties or {}),
            }
        )

    def _build_storeys(self):
        for storey in self.parsed_data.get("storeys", []):
            global_id = storey.get("global_id")
            node_id = self._composite_id(global_id)
            if not node_id:
                continue
            self._composite_ids[global_id] = node_id

            properties = {
                "id": node_id,
                "global_id": global_id,
                "name": storey.get("name"),
                "elevation": storey.get("elevation"),
                "ifc_type": storey.get("ifc_type", "IfcBuildingStorey"),
            }
            properties.update(self._provenance_props())

            self._add_node(label="Storey", node_id=node_id, properties=properties)

    def _build_elements(self):
        no_name = 0
        no_storey = 0

        for element in self.parsed_data.get("elements", []):
            self.report.objects_parsed += 1

            global_id = element.get("global_id")
            node_id = self._composite_id(global_id)
            if not node_id:
                self.report.objects_skipped += 1
                continue
            self._composite_ids[global_id] = node_id

            category = element.get("category") or "Element"
            label = self._clean_label(category)

            if not element.get("name"):
                no_name += 1
            if not element.get("storey_global_id"):
                no_storey += 1

            properties = {
                "id": node_id,
                "global_id": global_id,
                "ifc_type": element.get("ifc_type"),
                "category": label,
                "name": element.get("name"),
                "predefined_type": element.get("predefined_type"),
                "storey_name": element.get("storey_name"),
                "storey_global_id": element.get("storey_global_id"),
            }
            properties.update(self._provenance_props())

            if element.get("storey"):
                properties["storey_name"] = element.get("storey")

            if self._enricher is not None:
                result = self._enricher.enrich(element)
                properties.update(result.neo4j_props)

            self._add_node(
                label=label,
                node_id=node_id,
                properties=properties,
                extra_labels=["Element"] if label != "Element" else [],
            )

        if no_name:
            self.report.warnings.append(f"{no_name} elements have no Name.")
        if no_storey:
            self.report.warnings.append(f"{no_storey} elements have no storey assignment.")

    def _build_material_relationships(self):
        for element in self.parsed_data.get("elements", []):
            element_id = self._composite_ids.get(element.get("global_id"))
            if not element_id:
                continue

            for material in element.get("materials", []):
                if isinstance(material, str):
                    material_id = self._material_id(material)
                    material_props = {"id": material_id, "name": material, "type": "IfcMaterial"}
                    rel_props = {}

                else:
                    material_name = material.get("name")
                    set_name = material.get("set_name")
                    display_name = material_name or set_name
                    material_id = material.get("id") or self._material_id(display_name)

                    material_props = {
                        "id": material_id,
                        "name": display_name,
                        "type": material.get("material_ifc_type"),
                    }

                    rel_props = {
                        "assignment_type": material.get("assignment_type"),
                        "set_name": set_name,
                        "layer_index": material.get("layer_index"),
                        "thickness": material.get("thickness"),
                        "role": material.get("role"),
                    }

                if not material_id:
                    continue

                self._add_node(label="Material", node_id=material_id, properties=material_props)
                self._add_relationship(
                    start_id=element_id,
                    rel_type="HAS_MATERIAL",
                    end_id=material_id,
                    properties=rel_props,
                )

    def _build_property_nodes(self):
        for element in self.parsed_data.get("elements", []):
            source_id = self._composite_ids.get(element.get("global_id"))
            if not source_id:
                continue
            properties = element.get("properties", [])

            if isinstance(properties, dict):
                properties = [
                    {
                        "id": f"{source_id}:Property:{name}",
                        "pset": None,
                        "name": name,
                        "full_name": name,
                        "value": value,
                    }
                    for name, value in properties.items()
                ]

            for prop in properties:
                prop_id = prop.get("id") or self._property_id(source_id, prop.get("full_name") or prop.get("name"))

                self._add_node(
                    label="Property",
                    node_id=prop_id,
                    properties={
                        "id": prop_id,
                        "pset": prop.get("pset"),
                        "name": prop.get("name"),
                        "full_name": prop.get("full_name") or prop.get("name"),
                        "value": prop.get("value"),
                    },
                )
                self._add_relationship(start_id=source_id, rel_type="HAS_PROPERTY", end_id=prop_id)

    def _build_quantity_nodes(self):
        for element in self.parsed_data.get("elements", []):
            source_id = self._composite_ids.get(element.get("global_id"))
            if not source_id:
                continue
            quantities = element.get("quantities", [])

            if isinstance(quantities, dict):
                quantities = [
                    {
                        "id": f"{source_id}:Quantity:{name}",
                        "qset": None,
                        "name": name,
                        "full_name": name,
                        "value": value,
                        "unit": None,
                    }
                    for name, value in quantities.items()
                ]

            for quantity in quantities:
                quantity_id = quantity.get("id") or self._quantity_id(
                    source_id,
                    quantity.get("full_name") or quantity.get("name"),
                )

                self._add_node(
                    label="Quantity",
                    node_id=quantity_id,
                    properties={
                        "id": quantity_id,
                        "qset": quantity.get("qset"),
                        "name": quantity.get("name"),
                        "full_name": quantity.get("full_name") or quantity.get("name"),
                        "value": quantity.get("value"),
                        "unit": quantity.get("unit"),
                    },
                )
                self._add_relationship(start_id=source_id, rel_type="HAS_QUANTITY", end_id=quantity_id)

    def _build_ifc_relationships(self):
        dropped = 0

        for rel in self.parsed_data.get("relationships", []):
            self.report.relationships_parsed += 1

            start_id = self._composite_ids.get(rel.get("start_id"))
            end_id = self._composite_ids.get(rel.get("end_id"))
            if not start_id or not end_id:
                dropped += 1
                continue

            properties = dict(rel.get("properties") or {})

            if rel.get("source_ifc_relation"):
                properties["source_ifc_relation"] = rel.get("source_ifc_relation")

            before = len(self.relationships)
            self._add_relationship(
                start_id=start_id,
                rel_type=rel.get("type"),
                end_id=end_id,
                properties=properties,
            )
            if len(self.relationships) > before:
                self.report.relationships_imported += 1

        if dropped:
            self.report.relationships_skipped += dropped
            self.report.warnings.append(
                f"{dropped} relationships dropped — an endpoint was not imported as a node."
            )

    def _material_id(self, material_name: Optional[str]) -> Optional[str]:
        if not material_name:
            return None

        safe_name = (
            str(material_name)
            .strip()
            .lower()
            .replace(" ", "_")
            .replace("/", "_")
            .replace("\\", "_")
        )

        return f"Material::{safe_name}"

    def _property_id(self, source_id: str, property_name: Optional[str]) -> str:
        safe_name = self._safe_id_part(property_name or "unknown")
        return f"{source_id}:Property:{safe_name}"

    def _quantity_id(self, source_id: str, quantity_name: Optional[str]) -> str:
        safe_name = self._safe_id_part(quantity_name or "unknown")
        return f"{source_id}:Quantity:{safe_name}"

    def _safe_id_part(self, value: str) -> str:
        value = str(value).strip()
        value = re.sub(r"[^a-zA-Z0-9_.:-]", "_", value)
        return value

    def _clean_label(self, label: Optional[str]) -> str:
        if not label:
            return "Element"

        label = re.sub(r"[^a-zA-Z0-9_]", "_", str(label))

        if label not in GRAPH_LABELS:
            return "Element"

        return label

    def _clean_rel_type(self, rel_type: Optional[str]) -> str:
        if not rel_type:
            return "CONNECTED_TO"

        rel_type = re.sub(r"[^A-Z0-9_]", "_", str(rel_type).upper())

        return rel_type

    def _clean_properties(self, props: Dict[str, Any]) -> Dict[str, Any]:
        """Neo4j supports str/int/float/bool and lists thereof — no nested dicts."""
        clean: Dict[str, Any] = {}

        for key, value in props.items():
            if value is None:
                continue

            clean_key = re.sub(r"[^a-zA-Z0-9_]", "_", str(key))

            if isinstance(value, (str, int, float, bool)):
                clean[clean_key] = value

            elif isinstance(value, list):
                primitive_values = [
                    item for item in value
                    if isinstance(item, (str, int, float, bool))
                ]

                if primitive_values:
                    clean[clean_key] = primitive_values

            else:
                clean[clean_key] = str(value)

        return clean


if __name__ == "__main__":
    from ifc_graphrag.ingestion.parser import IFCParser

    parser = IFCParser("data\\FG_Y26_AR.ifc")
    parsed_data = parser.parse_all()

    graph_builder = IFCGraphBuilder(parsed_data)
    graph_data = graph_builder.build()

    print("Nodes:", len(graph_data["nodes"]))
    print("Relationships:", len(graph_data["relationships"]))

    print("\nExample nodes:")
    for node in graph_data["nodes"][:3]:
        print(node)

    print("\nExample relationships:")
    for rel in graph_data["relationships"][:3]:
        print(rel)
