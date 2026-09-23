"""
Projects the scheme-layer CSVs into an RDF graph (Turtle) for SHACL
validation, decoupled from the Neo4j property graph.

Two tiers, kept strictly separate so a shape file can never silently mix
project-specific assumptions into a portable rule:

  Tier 1 (always projected) - portable data any IFC4 model can supply:
    - element identity + IFC class            (rdf:type)
    - connectedTo topology                    (ex:connectedTo, symmetric)
    - system membership + predefinedType      (ex:memberOfSystem, ex:predefinedType)
    - DERIVED convenience rdf:type triples for system membership, e.g.
      ex:DrainageSystemMember / ex:VentSystemMember, generated from
      predefinedType so shapes can use plain sh:targetClass instead of a
      SPARQL-based target. Clearly labeled below - this is data
      materialized at projection time, not something shapes should assume
      is "native" IFC.

  Tier 2 (opt-in via --tier2) - project-specific Pset data, namespaced
    separately (tier2: prefix) so it can never be mistaken for portable
    Tier-1 facts. Only meaningful for shapes explicitly scoped to this
    project's data-delivery convention.

Usage:
    python project_to_rdf.py --in-dir scheme_layer/output --out scheme_layer/output/scheme.ttl
    python project_to_rdf.py --in-dir scheme_layer/output --out scheme_layer/output/scheme.ttl --tier2
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from rdflib import Graph, Literal, Namespace, RDF, RDFS, URIRef
from rdflib.namespace import XSD

RES = Namespace("https://example.org/scheme/resource/")
IFC = Namespace("https://example.org/scheme/ifc#")
EX = Namespace("https://example.org/scheme/tier1#")
EX2 = Namespace("https://example.org/scheme/tier2#")


def _slug(text: str) -> str:
    # \w is Unicode-aware in Python 3 (keeps CJK etc.), so non-ASCII system
    # and property names stay distinguishable instead of collapsing to
    # "unnamed" and colliding with each other.
    return re.sub(r"[^\w]+", "_", text.strip()).strip("_") or "unnamed"


def _element_uri(global_id: str) -> URIRef:
    return RES[global_id]


def _system_uri(system_name: str) -> URIRef:
    return RES[f"system_{_slug(system_name)}"]


def _predefined_type_to_class(predefined_type: str) -> URIRef | None:
    """DRAINAGE -> ex:DrainageSystemMember, VENT -> ex:VentSystemMember, ...
    Generic so new predefinedType values need no code change."""
    if not predefined_type or predefined_type.upper() in ("NOTDEFINED", "USERDEFINED"):
        return None
    class_local = predefined_type.strip().capitalize() + "SystemMember"
    return EX[class_local]


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def project_tier1(graph: Graph, in_dir: Path) -> None:
    elements = _read_csv(in_dir / "elements.csv")
    topology = _read_csv(in_dir / "topology_edges.csv")
    systems = _read_csv(in_dir / "system_membership.csv")

    for row in elements:
        el_uri = _element_uri(row["global_id"])
        graph.add((el_uri, RDF.type, IFC[row["ifc_class"]]))
        graph.add((el_uri, EX.globalId, Literal(row["global_id"])))
        if row.get("name"):
            graph.add((el_uri, RDFS.label, Literal(row["name"])))
        if row.get("predefined_type"):
            graph.add((el_uri, EX.elementPredefinedType, Literal(row["predefined_type"])))

    # connectedTo is a physical connection, not flow direction -> materialize
    # both directions explicitly (RDF has no built-in undirected edge).
    for row in topology:
        a, b = _element_uri(row["global_id_a"]), _element_uri(row["global_id_b"])
        graph.add((a, EX.connectedTo, b))
        graph.add((b, EX.connectedTo, a))

    for row in systems:
        el_uri = _element_uri(row["global_id"])
        sys_uri = _system_uri(row["system_name"])
        predefined_type = row.get("system_predefined_type", "")

        graph.add((sys_uri, RDF.type, EX.DistributionSystem))
        graph.add((sys_uri, RDFS.label, Literal(row["system_name"])))
        if predefined_type:
            graph.add((sys_uri, EX.predefinedType, Literal(predefined_type)))

        graph.add((el_uri, EX.memberOfSystem, sys_uri))

        # --- derived convenience materialization (Tier 1, clearly labeled) ---
        derived_class = _predefined_type_to_class(predefined_type)
        if derived_class is not None:
            graph.add((el_uri, RDF.type, derived_class))


def project_tier2(graph: Graph, in_dir: Path) -> None:
    psets_path = in_dir / "psets.csv"
    if not psets_path.exists():
        return
    for row in _read_csv(psets_path):
        if row.get("provenance") != "project-specific":
            continue
        el_uri = _element_uri(row["global_id"])
        prop_uri = RES[
            f"prop_{_slug(row['global_id'])}_{_slug(row['pset_name'])}_{_slug(row['property_name'])}"
        ]
        graph.add((el_uri, EX2.hasProjectProperty, prop_uri))
        graph.add((prop_uri, RDF.type, EX2.ProjectProperty))
        graph.add((prop_uri, EX2.psetName, Literal(row["pset_name"])))
        graph.add((prop_uri, EX2.propertyName, Literal(row["property_name"])))
        graph.add((prop_uri, EX2.propertyValue, Literal(row["property_value"])))


def build_graph(in_dir: Path, include_tier2: bool) -> Graph:
    graph = Graph()
    graph.bind("res", RES)
    graph.bind("ifc", IFC)
    graph.bind("ex", EX)
    if include_tier2:
        graph.bind("tier2", EX2)

    project_tier1(graph, in_dir)
    if include_tier2:
        project_tier2(graph, in_dir)

    return graph


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", default="scheme_layer/output", help="Directory containing the extraction CSVs")
    parser.add_argument("--out", default="scheme_layer/output/scheme.ttl", help="Output Turtle file")
    parser.add_argument(
        "--tier2",
        action="store_true",
        help="Also project project-specific Pset data (Tier 2), namespaced separately",
    )
    args = parser.parse_args()

    graph = build_graph(Path(args.in_dir), include_tier2=args.tier2)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    graph.serialize(destination=str(out_path), format="turtle")

    print(f"Projected {len(graph)} triples -> {out_path} (tier2={'on' if args.tier2 else 'off'})")


if __name__ == "__main__":
    main()
