from dataclasses import dataclass, asdict
from typing import Optional, List, Dict, Any, Tuple
import ifcopenshell
import ifcopenshell.util.element


@dataclass
class IFCElement:
    global_id: str
    ifc_type: str
    category: str
    name: Optional[str]
    predefined_type: Optional[str]
    storey_name: Optional[str]
    storey_global_id: Optional[str]
    materials: List[Dict[str, Any]]
    quantities: List[Dict[str, Any]]
    properties: List[Dict[str, Any]]


@dataclass
class IFCStorey:
    global_id: str
    ifc_type: str
    name: Optional[str]
    elevation: Optional[float]


@dataclass
class IFCRelationship:
    start_id: str
    type: str
    end_id: str
    source_ifc_relation: str
    properties: Dict[str, Any]


class IFCParser:
    """Parses an IFC file into Neo4j-ready dicts."""

    CATEGORY_MAP = {
        "IfcWall": "Wall",
        "IfcWallStandardCase": "Wall",
        "IfcSlab": "Slab",
        "IfcBeam": "Beam",
        "IfcColumn": "Column",
        "IfcOpeningElement": "Opening",
        "IfcDoor": "Door",
        "IfcWindow": "Window",
        "IfcSpace": "Space",
        "IfcStair": "Stair",
        "IfcRailing": "Railing",
        "IfcRoof": "Roof",
        "IfcCovering": "Covering",
        "IfcCurtainWall": "CurtainWall",
    }

    SUPPORTED_IFC_TYPES = set(CATEGORY_MAP.keys())

    def __init__(self, ifc_path: str):
        self.ifc_path = ifc_path
        self.model = ifcopenshell.open(ifc_path)

    def parse_elements(self) -> List[Dict[str, Any]]:
        elements: List[Dict[str, Any]] = []

        for element in self.model.by_type("IfcObject"):
            if not self._has_global_id(element):
                continue

            category = self._get_category(element)
            if category is None:
                continue

            storey = self._get_storey_info(element)

            parsed = IFCElement(
                global_id=element.GlobalId,
                ifc_type=element.is_a(),
                category=category,
                name=self._safe_get_attr(element, "Name"),
                predefined_type=self._get_predefined_type(element),
                storey_name=storey.get("name"),
                storey_global_id=storey.get("global_id"),
                materials=self._get_materials(element),
                quantities=self._get_quantities(element),
                properties=self._get_properties(element),
            )

            elements.append(asdict(parsed))

        return elements

    def parse_storeys(self) -> List[Dict[str, Any]]:
        storeys: List[Dict[str, Any]] = []

        for storey in self.model.by_type("IfcBuildingStorey"):
            if not self._has_global_id(storey):
                continue

            parsed = IFCStorey(
                global_id=storey.GlobalId,
                ifc_type=storey.is_a(),
                name=self._safe_get_attr(storey, "Name"),
                elevation=self._safe_get_attr(storey, "Elevation"),
            )

            storeys.append(asdict(parsed))

        return storeys

    def parse_materials(self) -> List[Dict[str, Any]]:
        """
        Unique materials across all elements.
        Thickness and layer_index live on HAS_MATERIAL relationships, not here.
        """
        material_map: Dict[str, Dict[str, Any]] = {}

        for element in self.model.by_type("IfcObject"):
            if not self._has_global_id(element):
                continue

            category = self._get_category(element)
            if category is None:
                continue

            for material in self._get_materials(element):
                name = material.get("name")
                if not name:
                    continue

                material_id = self._make_material_id(name)

                material_map[material_id] = {
                    "id": material_id,
                    "name": name,
                    "type": material.get("material_ifc_type"),
                }

        return sorted(material_map.values(), key=lambda x: x["name"])

    def parse_relationships(self) -> List[Dict[str, Any]]:
        relationships: List[IFCRelationship] = []

        relationships.extend(self._parse_storey_contains_spaces())
        relationships.extend(self._parse_spatial_containment())
        relationships.extend(self._parse_space_boundaries())
        relationships.extend(self._parse_element_connections())
        relationships.extend(self._parse_openings())
        relationships.extend(self._parse_fills_opening())

        return [asdict(rel) for rel in relationships]

    def parse_all(self) -> Dict[str, Any]:
        return {
            "storeys": self.parse_storeys(),
            "elements": self.parse_elements(),
            "materials": self.parse_materials(),
            "relationships": self.parse_relationships(),
        }

    def _parse_storey_contains_spaces(self) -> List[IFCRelationship]:
        # Some exporters use IfcRelAggregates for storey→space instead of IfcRelContainedInSpatialStructure
        relationships: List[IFCRelationship] = []

        for rel in self.model.by_type("IfcRelAggregates"):
            parent = getattr(rel, "RelatingObject", None)

            if not self._has_global_id(parent):
                continue

            if not parent.is_a("IfcBuildingStorey"):
                continue

            for child in getattr(rel, "RelatedObjects", []) or []:
                if self._has_global_id(child) and child.is_a("IfcSpace"):
                    relationships.append(
                        IFCRelationship(
                            start_id=parent.GlobalId,
                            type="CONTAINS",
                            end_id=child.GlobalId,
                            source_ifc_relation=rel.is_a(),
                            properties={},
                        )
                    )

        return relationships

    def _parse_spatial_containment(self) -> List[IFCRelationship]:
        relationships: List[IFCRelationship] = []

        for rel in self.model.by_type("IfcRelContainedInSpatialStructure"):
            structure = getattr(rel, "RelatingStructure", None)

            if not self._has_global_id(structure):
                continue

            for element in getattr(rel, "RelatedElements", []) or []:
                if not self._has_global_id(element):
                    continue

                if self._get_category(element) is None:
                    continue

                relationships.append(
                    IFCRelationship(
                        start_id=structure.GlobalId,
                        type="CONTAINS",
                        end_id=element.GlobalId,
                        source_ifc_relation=rel.is_a(),
                        properties={},
                    )
                )

        return relationships

    def _parse_space_boundaries(self) -> List[IFCRelationship]:
        relationships: List[IFCRelationship] = []

        for rel in self.model.by_type("IfcRelSpaceBoundary"):
            space = getattr(rel, "RelatingSpace", None)
            element = getattr(rel, "RelatedBuildingElement", None)

            if not self._has_global_id(space):
                continue

            if not self._has_global_id(element):
                continue

            if self._get_category(space) != "Space":
                continue

            if self._get_category(element) is None:
                continue

            relationships.append(
                IFCRelationship(
                    start_id=space.GlobalId,
                    type="BOUNDED_BY",
                    end_id=element.GlobalId,
                    source_ifc_relation=rel.is_a(),
                    properties={
                        "physical_or_virtual_boundary": self._safe_get_attr(
                            rel, "PhysicalOrVirtualBoundary"
                        ),
                        "internal_or_external_boundary": self._safe_get_attr(
                            rel, "InternalOrExternalBoundary"
                        ),
                    },
                )
            )

        return relationships

    def _parse_element_connections(self) -> List[IFCRelationship]:
        relationships: List[IFCRelationship] = []

        for rel in self.model.by_type("IfcRelConnectsElements"):
            a = getattr(rel, "RelatingElement", None)
            b = getattr(rel, "RelatedElement", None)

            if not self._has_global_id(a) or not self._has_global_id(b):
                continue

            if self._get_category(a) is None or self._get_category(b) is None:
                continue

            relationships.append(
                IFCRelationship(
                    start_id=a.GlobalId,
                    type="CONNECTED_TO",
                    end_id=b.GlobalId,
                    source_ifc_relation=rel.is_a(),
                    properties={},
                )
            )

        return relationships

    def _parse_openings(self) -> List[IFCRelationship]:
        relationships: List[IFCRelationship] = []

        for rel in self.model.by_type("IfcRelVoidsElement"):
            element = getattr(rel, "RelatingBuildingElement", None)
            opening = getattr(rel, "RelatedOpeningElement", None)

            if not self._has_global_id(element) or not self._has_global_id(opening):
                continue

            if self._get_category(element) is None:
                continue

            relationships.append(
                IFCRelationship(
                    start_id=element.GlobalId,
                    type="HAS_OPENING",
                    end_id=opening.GlobalId,
                    source_ifc_relation=rel.is_a(),
                    properties={},
                )
            )

        return relationships

    def _parse_fills_opening(self) -> List[IFCRelationship]:
        relationships: List[IFCRelationship] = []

        for rel in self.model.by_type("IfcRelFillsElement"):
            opening = getattr(rel, "RelatingOpeningElement", None)
            filling = getattr(rel, "RelatedBuildingElement", None)

            if not self._has_global_id(opening) or not self._has_global_id(filling):
                continue

            if self._get_category(filling) is None:
                continue

            relationships.append(
                IFCRelationship(
                    start_id=filling.GlobalId,
                    type="FILLS_OPENING",
                    end_id=opening.GlobalId,
                    source_ifc_relation=rel.is_a(),
                    properties={},
                )
            )

        return relationships

    def _get_category(self, element) -> Optional[str]:
        if element is None:
            return None

        for ifc_type, category in self.CATEGORY_MAP.items():
            try:
                if element.is_a(ifc_type):
                    return category
            except Exception:
                continue

        return None

    def _get_predefined_type(self, element) -> Optional[str]:
        value = self._safe_get_attr(element, "PredefinedType")
        return self._clean_value(value)

    def _get_storey_info(self, element) -> Dict[str, Optional[str]]:
        """Storey name + id for quick filtering; the CONTAINS relationship is the graph source of truth."""
        try:
            container = ifcopenshell.util.element.get_container(element)

            if container and container.is_a("IfcBuildingStorey"):
                return {
                    "name": self._safe_get_attr(container, "Name"),
                    "global_id": self._safe_get_attr(container, "GlobalId"),
                }

        except Exception:
            pass

        return {"name": None, "global_id": None}

    def _has_global_id(self, entity) -> bool:
        return entity is not None and bool(getattr(entity, "GlobalId", None))

    def _safe_get_attr(self, entity, attr: str) -> Any:
        try:
            return getattr(entity, attr, None)
        except Exception:
            return None

    def _get_materials(self, element) -> List[Dict[str, Any]]:
        """Handles IfcMaterial, LayerSet, LayerSetUsage, ConstituentSet, and ProfileSet."""
        materials: List[Dict[str, Any]] = []

        try:
            material = ifcopenshell.util.element.get_material(element)

            if material is None:
                return []

            if material.is_a("IfcMaterial"):
                materials.append(
                    self._material_dict(
                        material=material,
                        material_type="IfcMaterial",
                        set_name=None,
                        layer_index=None,
                        thickness=None,
                    )
                )

            elif material.is_a("IfcMaterialLayerSet"):
                set_name = self._safe_get_attr(material, "LayerSetName")

                for index, layer in enumerate(getattr(material, "MaterialLayers", []) or []):
                    layer_material = getattr(layer, "Material", None)
                    if layer_material:
                        materials.append(
                            self._material_dict(
                                material=layer_material,
                                material_type="IfcMaterialLayer",
                                set_name=set_name,
                                layer_index=index,
                                thickness=self._safe_get_attr(layer, "LayerThickness"),
                            )
                        )

            elif material.is_a("IfcMaterialLayerSetUsage"):
                layer_set = getattr(material, "ForLayerSet", None)
                set_name = self._safe_get_attr(layer_set, "LayerSetName")

                for index, layer in enumerate(getattr(layer_set, "MaterialLayers", []) or []):
                    layer_material = getattr(layer, "Material", None)
                    if layer_material:
                        materials.append(
                            self._material_dict(
                                material=layer_material,
                                material_type="IfcMaterialLayer",
                                set_name=set_name,
                                layer_index=index,
                                thickness=self._safe_get_attr(layer, "LayerThickness"),
                            )
                        )

            elif material.is_a("IfcMaterialConstituentSet"):
                set_name = self._safe_get_attr(material, "Name")

                for index, constituent in enumerate(
                    getattr(material, "MaterialConstituents", []) or []
                ):
                    constituent_material = getattr(constituent, "Material", None)
                    if constituent_material:
                        materials.append(
                            self._material_dict(
                                material=constituent_material,
                                material_type="IfcMaterialConstituent",
                                set_name=set_name,
                                layer_index=index,
                                thickness=None,
                                role=self._safe_get_attr(constituent, "Name"),
                            )
                        )

            elif material.is_a("IfcMaterialProfileSet"):
                set_name = self._safe_get_attr(material, "Name")

                for index, profile in enumerate(getattr(material, "MaterialProfiles", []) or []):
                    profile_material = getattr(profile, "Material", None)
                    if profile_material:
                        materials.append(
                            self._material_dict(
                                material=profile_material,
                                material_type="IfcMaterialProfile",
                                set_name=set_name,
                                layer_index=index,
                                thickness=None,
                                role=self._safe_get_attr(profile, "Name"),
                            )
                        )

        except Exception:
            return []

        return self._deduplicate_materials(materials)

    _PLACEHOLDER_NAMES = frozenset({
        "<unnamed>", "unnamed", "(unnamed)", "(none)", "none", "", "-", "default",
    })

    def _normalize_name(self, name) -> Optional[str]:
        if name is None:
            return None
        stripped = str(name).strip()
        if stripped.lower() in self._PLACEHOLDER_NAMES:
            return None
        return stripped

    def _material_dict(
        self,
        material,
        material_type: str,
        set_name: Optional[str],
        layer_index: Optional[int],
        thickness: Optional[float],
        role: Optional[str] = None,
    ) -> Dict[str, Any]:
        name = self._normalize_name(self._safe_get_attr(material, "Name"))

        return {
            "id": self._make_material_id(name),
            "name": name,
            "material_ifc_type": material.is_a() if material else None,
            "assignment_type": material_type,
            "set_name": set_name,
            "layer_index": layer_index,
            "thickness": self._clean_value(thickness),
            "role": role,
        }

    def _make_material_id(self, name: Optional[str]) -> Optional[str]:
        if not name:
            return None

        return (
            str(name)
            .strip()
            .lower()
            .replace(" ", "_")
            .replace("/", "_")
            .replace("\\", "_")
        )

    def _deduplicate_materials(
        self, materials: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        unique: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

        for mat in materials:
            key = (
                mat.get("id"),
                mat.get("assignment_type"),
                mat.get("set_name"),
                mat.get("layer_index"),
                mat.get("thickness"),
                mat.get("role"),
            )
            unique[key] = mat

        return list(unique.values())

    def _get_properties(self, element) -> List[Dict[str, Any]]:
        properties: List[Dict[str, Any]] = []

        try:
            psets = ifcopenshell.util.element.get_psets(element, psets_only=True)

            for pset_name, pset_values in psets.items():
                for key, value in pset_values.items():
                    if key == "id":
                        continue

                    properties.append(
                        {
                            "id": self._make_property_id(element, pset_name, key),
                            "pset": pset_name,
                            "name": key,
                            "full_name": f"{pset_name}.{key}",
                            "value": self._clean_value(value),
                        }
                    )

        except Exception:
            pass

        return properties

    def _get_quantities(self, element) -> List[Dict[str, Any]]:
        quantities: List[Dict[str, Any]] = []

        try:
            qtos = ifcopenshell.util.element.get_psets(element, qtos_only=True)

            for qset_name, qset_values in qtos.items():
                for key, value in qset_values.items():
                    if key == "id":
                        continue

                    quantities.append(
                        {
                            "id": self._make_quantity_id(element, qset_name, key),
                            "qset": qset_name,
                            "name": key,
                            "full_name": f"{qset_name}.{key}",
                            "value": self._clean_value(value),
                            "unit": self._infer_quantity_unit(key),
                        }
                    )

        except Exception:
            pass

        return quantities

    def _make_property_id(self, element, pset_name: str, property_name: str) -> str:
        return f"{element.GlobalId}:{pset_name}:{property_name}"

    def _make_quantity_id(self, element, qset_name: str, quantity_name: str) -> str:
        return f"{element.GlobalId}:{qset_name}:{quantity_name}"

    def _infer_quantity_unit(self, quantity_name: str) -> Optional[str]:
        name = quantity_name.lower()

        if "area" in name:
            return "m2"

        if "volume" in name:
            return "m3"

        if (
            "length" in name
            or "height" in name
            or "width" in name
            or "depth" in name
            or "perimeter" in name
        ):
            return "m"

        if "count" in name or "number" in name:
            return "count"

        return None

    def _clean_value(self, value):
        """Unwraps IFC select/wrapped types into plain Python values."""
        if value is None:
            return None

        if isinstance(value, (str, int, float, bool)):
            return value

        if isinstance(value, (list, tuple)):
            return [self._clean_value(v) for v in value]

        if isinstance(value, dict):
            return {k: self._clean_value(v) for k, v in value.items()}

        if hasattr(value, "wrappedValue"):
            return self._clean_value(value.wrappedValue)

        try:
            return str(value)
        except Exception:
            return None


if __name__ == "__main__":
    parser = IFCParser("data\\FG_Y26_AR.ifc")

    data = parser.parse_all()

    print("Storeys:", len(data["storeys"]))
    print("Elements:", len(data["elements"]))
    print("Materials:", len(data["materials"]))
    print("Relationships:", len(data["relationships"]))

    if data["elements"]:
        print("\nExample element:")
        print(data["elements"][0])

    if data["relationships"]:
        print("\nExample relationship:")
        print(data["relationships"][0])
