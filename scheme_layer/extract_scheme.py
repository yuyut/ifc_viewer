"""
Scheme-layer extraction: pulls a domain-scoped subset of an IFC4 model into
four flat CSVs (elements, psets, topology_edges, system_membership).

The pipeline is parameterized so it generalizes across IFC models/domains:
see README.md for what to change when pointing this at a different model.

Usage:
    python extract_scheme.py data/model.ifc --out-dir scheme_layer/output
    python extract_scheme.py data/model.ifc --classes IfcDuctSegment IfcDuctFitting
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import ifcopenshell

# Domain-relevant IFC classes to extract. Override with --classes for other
# domains (e.g. HVAC: IfcDuctSegment, IfcDuctFitting, IfcAirTerminal).
DEFAULT_RELEVANT_CLASSES = [
    "IfcWasteTerminal",
    "IfcFlowTerminal",
    "IfcPipeSegment",
    "IfcPipeFitting",
]

# Project-specific Pset naming convention, e.g. "PSet_TW_MEP" (this project's
# office prefixes custom Psets with "PSet_" + a discipline code). Override
# with --project-pset-pattern for a different office's convention.
DEFAULT_PROJECT_PSET_PATTERN = r"^PSet_[A-Za-z0-9]+_"

# buildingSMART standard Pset naming convention, e.g. "Pset_WallCommon".
# Rarely needs changing across models since it's the IFC spec's own prefix.
DEFAULT_STANDARD_PSET_PATTERN = r"^Pset_"


@dataclass
class ExtractionConfig:
    ifc_path: str
    out_dir: str
    relevant_classes: list[str] = field(default_factory=lambda: list(DEFAULT_RELEVANT_CLASSES))
    project_pset_pattern: str = DEFAULT_PROJECT_PSET_PATTERN
    standard_pset_pattern: str = DEFAULT_STANDARD_PSET_PATTERN


def _rows_from_elements(ifc_file, relevant_classes: list[str]) -> tuple[list[dict], dict]:
    """Returns (elements.csv rows, {global_id: element}) for the relevant classes."""
    rows = []
    elements_by_id = {}
    for ifc_class in relevant_classes:
        for el in ifc_file.by_type(ifc_class):
            global_id = el.GlobalId
            elements_by_id[global_id] = el
            rows.append(
                {
                    "global_id": global_id,
                    "ifc_class": el.is_a(),
                    "name": getattr(el, "Name", None) or "",
                    "predefined_type": getattr(el, "PredefinedType", None) or "",
                    "object_type": getattr(el, "ObjectType", None) or "",
                }
            )
    return rows, elements_by_id


def _classify_pset_provenance(pset_name: str, project_pattern: str, standard_pattern: str) -> str | None:
    """Returns 'project-specific', 'standard', or None (not included)."""
    if re.match(project_pattern, pset_name):
        return "project-specific"
    if re.match(standard_pattern, pset_name):
        return "standard"
    return None


def _rows_from_psets(
    elements_by_id: dict, project_pattern: str, standard_pattern: str
) -> list[dict]:
    rows = []
    for global_id, el in elements_by_id.items():
        for rel in getattr(el, "IsDefinedBy", None) or []:
            if not rel.is_a("IfcRelDefinesByProperties"):
                continue
            prop_def = rel.RelatingPropertyDefinition
            if not prop_def.is_a("IfcPropertySet"):
                continue
            provenance = _classify_pset_provenance(prop_def.Name, project_pattern, standard_pattern)
            if provenance is None:
                continue
            for prop in prop_def.HasProperties or []:
                if not prop.is_a("IfcPropertySingleValue"):
                    continue
                value = prop.NominalValue.wrappedValue if prop.NominalValue else None
                rows.append(
                    {
                        "global_id": global_id,
                        "pset_name": prop_def.Name,
                        "property_name": prop.Name,
                        "property_value": value,
                        "provenance": provenance,
                    }
                )
    return rows


def _build_port_to_element_map(ifc_file) -> dict:
    """Maps port GlobalId -> hosting element, from both port-hosting relationship
    styles seen in the wild (IfcRelConnectsPortToElement, and IfcRelNests where
    a non-port element nests IfcDistributionPort children)."""
    port_to_element = {}

    for rel in ifc_file.by_type("IfcRelConnectsPortToElement"):
        port_to_element[rel.RelatingPort.GlobalId] = rel.RelatedElement

    for rel in ifc_file.by_type("IfcRelNests"):
        parent = rel.RelatingObject
        if parent.is_a("IfcPort"):
            continue
        for child in rel.RelatedObjects:
            if child.is_a("IfcPort"):
                port_to_element.setdefault(child.GlobalId, parent)

    return port_to_element


def _rows_from_topology(ifc_file, elements_by_id: dict) -> list[dict]:
    """Collapses the port-hop chain (element -> port -> port -> element) into
    direct element-to-element edges. Only edges between elements already in
    the extracted domain subset are kept."""
    port_to_element = _build_port_to_element_map(ifc_file)

    seen_pairs = set()
    rows = []
    for rel in ifc_file.by_type("IfcRelConnectsPorts"):
        port_a = rel.RelatingPort.GlobalId
        port_b = rel.RelatedPort.GlobalId
        el_a = port_to_element.get(port_a)
        el_b = port_to_element.get(port_b)
        if el_a is None or el_b is None:
            continue
        if el_a.GlobalId == el_b.GlobalId:
            continue
        if el_a.GlobalId not in elements_by_id or el_b.GlobalId not in elements_by_id:
            continue

        pair_key = tuple(sorted((el_a.GlobalId, el_b.GlobalId)))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        rows.append(
            {
                "global_id_a": pair_key[0],
                "global_id_b": pair_key[1],
                "ifc_class_a": elements_by_id[pair_key[0]].is_a(),
                "ifc_class_b": elements_by_id[pair_key[1]].is_a(),
            }
        )
    return rows


def _rows_from_system_membership(ifc_file) -> list[dict]:
    """Sourced from IfcRelAssignsToGroup where the group is an
    IfcDistributionSystem, using its native PredefinedType (e.g. DRAINAGE,
    VENT). Preferred over custom system-classification Psets because it's
    a standards-based, portable IFC construct."""
    rows = []
    for rel in ifc_file.by_type("IfcRelAssignsToGroup"):
        group = rel.RelatingGroup
        if not group.is_a("IfcDistributionSystem"):
            continue
        system_name = group.Name or group.GlobalId
        predefined_type = group.PredefinedType or ""
        for member in rel.RelatedObjects:
            if not hasattr(member, "GlobalId"):
                continue
            rows.append(
                {
                    "global_id": member.GlobalId,
                    "system_name": system_name,
                    "system_predefined_type": predefined_type,
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def extract(config: ExtractionConfig) -> dict[str, int]:
    ifc_file = ifcopenshell.open(config.ifc_path)
    out_dir = Path(config.out_dir)

    element_rows, elements_by_id = _rows_from_elements(ifc_file, config.relevant_classes)
    pset_rows = _rows_from_psets(elements_by_id, config.project_pset_pattern, config.standard_pset_pattern)
    topology_rows = _rows_from_topology(ifc_file, elements_by_id)
    system_rows = _rows_from_system_membership(ifc_file)

    _write_csv(
        out_dir / "elements.csv",
        element_rows,
        ["global_id", "ifc_class", "name", "predefined_type", "object_type"],
    )
    _write_csv(
        out_dir / "psets.csv",
        pset_rows,
        ["global_id", "pset_name", "property_name", "property_value", "provenance"],
    )
    _write_csv(
        out_dir / "topology_edges.csv",
        topology_rows,
        ["global_id_a", "global_id_b", "ifc_class_a", "ifc_class_b"],
    )
    _write_csv(
        out_dir / "system_membership.csv",
        system_rows,
        ["global_id", "system_name", "system_predefined_type"],
    )

    return {
        "elements": len(element_rows),
        "psets": len(pset_rows),
        "topology_edges": len(topology_rows),
        "system_membership": len(system_rows),
    }


def main() -> None:
    # IFC paths/names are frequently non-ASCII; Windows consoles default to a
    # legacy codepage that can't print them, so force UTF-8 stdout instead of
    # crashing after a successful extraction.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ifc_path", help="Path to an IFC4 file")
    parser.add_argument("--out-dir", default="scheme_layer/output", help="Directory to write the four CSVs")
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help=f"IFC classes to extract (default: {' '.join(DEFAULT_RELEVANT_CLASSES)})",
    )
    parser.add_argument(
        "--project-pset-pattern",
        default=DEFAULT_PROJECT_PSET_PATTERN,
        help="Regex matching project-specific Pset names (default: %(default)s)",
    )
    parser.add_argument(
        "--standard-pset-pattern",
        default=DEFAULT_STANDARD_PSET_PATTERN,
        help="Regex matching standard buildingSMART Pset names (default: %(default)s)",
    )
    args = parser.parse_args()

    config = ExtractionConfig(
        ifc_path=args.ifc_path,
        out_dir=args.out_dir,
        relevant_classes=args.classes or list(DEFAULT_RELEVANT_CLASSES),
        project_pset_pattern=args.project_pset_pattern,
        standard_pset_pattern=args.standard_pset_pattern,
    )
    counts = extract(config)
    print(f"Extracted from {args.ifc_path} -> {args.out_dir}")
    for name, count in counts.items():
        print(f"  {name}: {count} rows")


if __name__ == "__main__":
    main()
