"""
Runs the Tier-1 SHACL shapes against the projected RDF graph with pyshacl,
and turns the raw SHACL results graph into a structured, traceable report.

Usage:
    python validate.py --graph scheme_layer/output/scheme.ttl \
                        --shapes scheme_layer/shapes_tier1.ttl \
                        --out scheme_layer/output/validation_report.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from pyshacl import validate
from rdflib import BNode, Graph, Namespace
from rdflib.namespace import RDF

SH = Namespace("http://www.w3.org/ns/shacl#")
EX = Namespace("https://example.org/scheme/tier1#")

REPORT_FIELDS = ["global_id", "focus_node", "severity", "shape", "message"]


def _local_name(uri) -> str:
    text = str(uri)
    for sep in ("#", "/"):
        if sep in text:
            return text.rsplit(sep, 1)[-1]
    return text


def _severity_label(severity_uri) -> str:
    return _local_name(severity_uri)  # sh:Violation -> "Violation", sh:Warning -> "Warning"


def _named_rule_shape(source_shape, shapes_graph: Graph):
    """sh:sourceShape often points at an *anonymous* sh:property blank node,
    not the named NodeShape a human would recognize as "the rule". Walk up
    to the nearest named ancestor shape (via sh:property) so the report's
    "shape" column identifies an actual rule from shapes_tier1.ttl instead
    of an opaque blank-node id."""
    if not isinstance(source_shape, BNode):
        return source_shape
    for parent in shapes_graph.subjects(SH.property, source_shape):
        if not isinstance(parent, BNode):
            return parent
    return source_shape


def parse_results(results_graph: Graph, data_graph: Graph, shapes_graph: Graph) -> list[dict]:
    """Turns sh:ValidationResult nodes into flat, traceable rows: which
    element (GlobalId), which rule (shape), what severity, what message."""
    rows = []
    for result in results_graph.subjects(RDF.type, SH.ValidationResult):
        focus_node = results_graph.value(result, SH.focusNode)
        severity = results_graph.value(result, SH.resultSeverity)
        message = results_graph.value(result, SH.resultMessage)
        source_shape = results_graph.value(result, SH.sourceShape)
        named_shape = _named_rule_shape(source_shape, shapes_graph) if source_shape is not None else None

        global_id = data_graph.value(focus_node, EX.globalId) if focus_node is not None else None

        rows.append(
            {
                "global_id": str(global_id) if global_id is not None else "",
                "focus_node": str(focus_node) if focus_node is not None else "",
                "severity": _severity_label(severity) if severity is not None else "",
                "shape": _local_name(named_shape) if named_shape is not None else "",
                "message": str(message) if message is not None else "",
            }
        )
    return rows


def run_validation(graph_path: Path, shapes_path: Path):
    data_graph = Graph().parse(str(graph_path), format="turtle")
    shapes_graph = Graph().parse(str(shapes_path), format="turtle")

    conforms, results_graph, results_text = validate(
        data_graph,
        shacl_graph=shapes_graph,
        advanced=True,  # required for the sh:zeroOrMorePath / qualifiedValueShape composition in shapes_tier1.ttl
        allow_warnings=True,  # a Warning-only result set still "conforms" - warnings are data-completeness gaps, not violations
    )

    rows = parse_results(results_graph, data_graph, shapes_graph)
    return conforms, rows, results_text


def write_report(rows: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", default="scheme_layer/output/scheme.ttl", help="Projected RDF graph (Turtle)")
    parser.add_argument("--shapes", default="scheme_layer/shapes_tier1.ttl", help="SHACL shapes file (Turtle)")
    parser.add_argument(
        "--out", default="scheme_layer/output/validation_report.csv", help="Where to write the structured CSV report"
    )
    parser.add_argument("--verbose", action="store_true", help="Print pyshacl's raw text report too")
    args = parser.parse_args()

    conforms, rows, results_text = run_validation(Path(args.graph), Path(args.shapes))
    write_report(rows, Path(args.out))

    violations = [r for r in rows if r["severity"] == "Violation"]
    warnings = [r for r in rows if r["severity"] == "Warning"]

    print(f"conforms (Violation-free): {conforms}")
    print(f"  {len(violations)} violation(s)")
    print(f"  {len(warnings)} data-completeness warning(s)")
    print(f"Structured report -> {args.out}")

    if args.verbose:
        print("\n--- pyshacl raw report ---")
        print(results_text)


if __name__ == "__main__":
    main()
