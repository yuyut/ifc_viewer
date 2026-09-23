"""Compile a Pattern-layer YAML file into Cypher for Neo4j.

Builds only the Pattern / Context / Problem structure described in
pattern_layer/README.md. It does NOT link patterns to project-specific IFC
Scheme elements (:Pattern)-[:REALIZED_BY]->(:IfcElement) -- that linking is a
separate, manual, project-specific step and is intentionally out of scope
here.

Usage:
    python yaml_to_cypher.py <patterns.yaml> > patterns.cypher
"""

import hashlib
import json
import sys

import yaml

# Top-level YAML keys that get special handling and are therefore excluded
# from the generic "copy every scalar field onto the Pattern node" pass.
RESERVED_KEYS = {"pattern_id", "context", "problem", "solution", "alternatives_considered", "grounded_in"}

REQUIRED_KEYS = ("pattern_id", "context", "problem", "solution")

_MISSING = object()


def escape_string(value):
    return value.replace("\\", "\\\\").replace("'", "\\'")


def cypher_literal(value):
    """Return a Cypher literal for value, or None if the field should be skipped."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return "'" + escape_string(value) + "'"
    if isinstance(value, list):
        if all(not isinstance(item, (dict, list)) for item in value):
            items = [cypher_literal(item) for item in value]
            if any(item is None for item in items):
                # A null inside a list still needs a literal; Cypher has no
                # concept of a "skip" here, so fall back to the JSON encoding.
                return "'" + escape_string(json.dumps(value, ensure_ascii=False, sort_keys=True)) + "'"
            return "[" + ", ".join(items) + "]"
        return "'" + escape_string(json.dumps(value, ensure_ascii=False, sort_keys=True)) + "'"
    if isinstance(value, dict):
        return "'" + escape_string(json.dumps(value, ensure_ascii=False, sort_keys=True)) + "'"
    raise TypeError(f"Unsupported YAML value type: {type(value)!r}")


def set_clauses(var, properties, prefix=""):
    """Build a list of 'var.prop = literal' fragments, skipping null/missing fields."""
    clauses = []
    for key, value in properties.items():
        literal = cypher_literal(value)
        if literal is None:
            continue
        clauses.append(f"{var}.{prefix}{key} = {literal}")
    return clauses


def context_key(context):
    """Content-derived merge key so identical Contexts collapse into one node."""
    canonical = json.dumps(context, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_entries(path):
    with open(path, "r", encoding="utf-8") as f:
        entries = yaml.safe_load(f)
    if entries is None:
        return []
    if not isinstance(entries, list):
        raise ValueError("Top-level YAML document must be a list of pattern entries")
    return entries


def validate_required_fields(entries):
    for i, entry in enumerate(entries):
        pattern_id = entry.get("pattern_id", f"<entry #{i}>")
        for key in REQUIRED_KEYS:
            if key not in entry or entry[key] is None:
                raise ValueError(f"Pattern '{pattern_id}': missing required field '{key}'")


def validate_no_duplicate_ids(entries):
    seen = {}
    for entry in entries:
        pid = entry["pattern_id"]
        if pid in seen:
            raise ValueError(f"Duplicate pattern_id '{pid}' (top-level entries must be unique)")
        seen[pid] = entry


def compare_contexts(context_a, context_b):
    """Return the sorted list of top-level field names that differ between two contexts."""
    keys = set(context_a) | set(context_b)
    diffs = []
    for key in sorted(keys):
        if context_a.get(key, _MISSING) != context_b.get(key, _MISSING):
            diffs.append(key)
    return diffs


def find_context_mismatches(entries):
    """Check every alternatives_considered pair for divergent Context nodes.

    Two patterns that are alternatives to each other (same situation, different
    chosen solution) must produce an identical Context. A field that differs
    between them is very likely a solution-describing field that was
    misclassified as a context field.
    """
    by_id = {entry["pattern_id"]: entry for entry in entries}
    mismatches = []
    seen_pairs = set()

    for entry in entries:
        this_id = entry["pattern_id"]
        this_context = entry.get("context") or {}
        for alt in entry.get("alternatives_considered") or []:
            other_id = alt.get("option")
            other_entry = by_id.get(other_id)
            if other_entry is None:
                # Referenced pattern hasn't been loaded with its own top-level
                # entry yet (incremental loading) -- nothing to compare against.
                continue

            pair_key = frozenset((this_id, other_id))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            other_context = other_entry.get("context") or {}
            diffs = compare_contexts(this_context, other_context)
            if diffs:
                mismatches.append((this_id, other_id, diffs))

    return mismatches


def report_mismatches(mismatches):
    for pattern_a, pattern_b, diffs in mismatches:
        field_list = ", ".join(diffs)
        print(
            f"WARNING: Context mismatch between alternative patterns "
            f"'{pattern_a}' and '{pattern_b}' -- differing context field(s): {field_list}. "
            f"This usually means one of these fields actually describes the chosen "
            f"solution, not the situation, and belongs under 'solution' instead of 'context'.",
            file=sys.stderr,
        )


def generate_constraint():
    return "CREATE CONSTRAINT pattern_id_unique IF NOT EXISTS FOR (p:Pattern) REQUIRE p.patternId IS UNIQUE;"


def generate_pattern_statements(entry):
    statements = []
    pattern_id = entry["pattern_id"]
    pattern_id_literal = cypher_literal(pattern_id)

    # --- Pattern node: patternId + scalar top-level fields + solution_-prefixed solution ---
    top_level_props = {k: v for k, v in entry.items() if k not in RESERVED_KEYS and k != "pattern_id"}
    solution = entry["solution"]

    clauses = set_clauses("p", top_level_props)
    clauses += set_clauses("p", solution, prefix="solution_")

    stmt = f"MERGE (p:Pattern {{patternId: {pattern_id_literal}}})"
    if clauses:
        stmt += "\nSET " + ",\n    ".join(clauses)
    statements.append(stmt + ";")

    # --- Context node, merged on a content-derived key ---
    context = entry["context"]
    ctx_key_literal = cypher_literal(context_key(context))
    ctx_clauses = set_clauses("c", context)
    ctx_stmt = f"MERGE (c:Context {{contextKey: {ctx_key_literal}}})"
    if ctx_clauses:
        ctx_stmt += "\nSET " + ",\n    ".join(ctx_clauses)
    statements.append(ctx_stmt + ";")

    statements.append(
        f"MATCH (p:Pattern {{patternId: {pattern_id_literal}}}), "
        f"(c:Context {{contextKey: {ctx_key_literal}}})\n"
        f"MERGE (p)-[:APPLIES_IN]->(c);"
    )

    # --- Problem node, merged on name ---
    problem_literal = cypher_literal(entry["problem"])
    statements.append(f"MERGE (prob:Problem {{name: {problem_literal}}});")
    statements.append(
        f"MATCH (p:Pattern {{patternId: {pattern_id_literal}}}), "
        f"(prob:Problem {{name: {problem_literal}}})\n"
        f"MERGE (p)-[:SOLVES]->(prob);"
    )

    # --- alternatives_considered ---
    for alt in entry.get("alternatives_considered") or []:
        option_literal = cypher_literal(alt["option"])
        rel_props = {}
        if "rejected_because" in alt and alt["rejected_because"] is not None:
            rel_props["rejectedBecause"] = alt["rejected_because"]
        if "note" in alt and alt["note"] is not None:
            rel_props["note"] = alt["note"]

        statements.append(f"MERGE (alt:Pattern {{patternId: {option_literal}}});")

        rel_clause = ""
        if rel_props:
            prop_items = []
            for k, v in rel_props.items():
                literal = cypher_literal(v)
                if literal is not None:
                    prop_items.append(f"{k}: {literal}")
            if prop_items:
                rel_clause = " {" + ", ".join(prop_items) + "}"

        statements.append(
            f"MATCH (p:Pattern {{patternId: {pattern_id_literal}}}), "
            f"(alt:Pattern {{patternId: {option_literal}}})\n"
            f"MERGE (p)-[:CONSIDERED_ALTERNATIVE{rel_clause}]->(alt);"
        )

    # --- grounded_in ---
    grounded_in = entry.get("grounded_in")
    if grounded_in is not None:
        shape_literal = cypher_literal(grounded_in)
        statements.append(f"MERGE (s:Shape {{shapeId: {shape_literal}}});")
        statements.append(
            f"MATCH (p:Pattern {{patternId: {pattern_id_literal}}}), "
            f"(s:Shape {{shapeId: {shape_literal}}})\n"
            f"MERGE (p)-[:GROUNDED_IN]->(s);"
        )

    return statements


def generate_cypher(entries):
    lines = [
        "// Generated by pattern_layer/yaml_to_cypher.py -- do not edit by hand.",
        "// Builds Pattern/Context/Problem structure only. Linking patterns to",
        "// project-specific IFC Scheme elements (:Pattern)-[:REALIZED_BY]->(:IfcElement)",
        "// is a separate, manual step -- see pattern_layer/README.md.",
        "",
        generate_constraint(),
        "",
    ]
    for entry in entries:
        lines.append(f"// --- {entry['pattern_id']} ---")
        lines.extend(generate_pattern_statements(entry))
        lines.append("")
    return "\n".join(lines)


def main():
    if len(sys.argv) != 2:
        print("Usage: python yaml_to_cypher.py <patterns.yaml>", file=sys.stderr)
        sys.exit(2)

    path = sys.argv[1]
    entries = load_entries(path)

    try:
        validate_required_fields(entries)
        validate_no_duplicate_ids(entries)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    mismatches = find_context_mismatches(entries)
    if mismatches:
        report_mismatches(mismatches)
        print(
            f"ERROR: refusing to generate Cypher -- {len(mismatches)} alternative-pattern "
            f"pair(s) have divergent Context nodes (see warnings above). Fix the YAML and rerun.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(generate_cypher(entries))


if __name__ == "__main__":
    main()
