# Pattern-layer YAML → Neo4j loader

Compiles a YAML file of design patterns (situational reasoning behind design
choices — "given this context, this problem, we chose this solution over
these alternatives") into Cypher for Neo4j, as part of the five-layer BIM
knowledge framework (Foundation, Product, Construction, Application, Scheme).

**Scope: this loader builds the Pattern/Context/Problem structure only.**
Linking a pattern to the project-specific IFC Scheme elements it was actually
applied to — `(:Pattern)-[:REALIZED_BY]->(:IfcElement)` — is a **separate,
manual step requiring domain judgment**. It is not attempted here and should
not be inferred or automated: which elements in a given project realize a
given pattern is a project-specific call, not something derivable from the
pattern YAML alone.

## Relation to the team's `design-kb` / `team-graph` (export 2026-09-22)

This loader is a prototype. Its schema does **not** match the Pattern graphs
the research team uses in condition C3:

| Here | `team-graph` / `design-kb` |
|---|---|
| `:Pattern` + separate `:Context` / `:Problem` nodes | `:DesignConcept` (L4), `:ConstructionMethod` (L3), `:Product` (L2), with `context` / `problem` / `solution` as string properties, plus `threshold`, `grounding_status` and `layer` |
| `CONSIDERED_ALTERNATIVE {rejectedBecause}` | `(:DesignConcept)-[:REALIZED_BY {status: selected\|rejected\|candidate, reject_reason}]->(:ConstructionMethod)` |
| `GROUNDED_IN -> :Shape` (SHACL) | `CONSTRAINED_BY -> :GroundTruth {gt_id, content, source}` (for example `GT_SAME_FLOOR_DRAIN` = 建築技術規則設備編 §29-1) |
| — | `(:IDSRule)-[:DERIVED_FROM]->(pattern)`, `IN_LAYER`, `MAINTAINS`, `PatternStage` / `Milestone` |

**Name clash:** this README reserves `REALIZED_BY` for Pattern → IfcElement.
In `team-graph`, `REALIZED_BY` means L4 pattern → L3 pattern. Choose a
different name for the element link (for example `APPLIED_TO`) before the two
graphs are ever queried together.

The sample YAML (`tests/patterns_valid.yaml`, "TW building code, Article 12.4")
is invented test data. The real same-floor-drainage content is in the export's
`DC_SAME_FLOOR_DRAIN_PAT`, `DC_WALL_FRONT_PIPING`, `CM_RAISED_FLOOR` and
`CM_RECESSED_SLAB` nodes. The 23 CON-SFD / KU-SFD / REG-SFD cards shown on
9/17 are not in either database.

## Input format

A YAML list of entries; see [`tests/patterns_valid.yaml`](tests/patterns_valid.yaml)
for a worked example. Each entry has:

- `pattern_id` — unique string.
- `source` — document + page/slide reference, for provenance.
- other scalar metadata (e.g. `orientation`) — optional, domain-specific.
- `context` — dict of *situational* conditions (building type, jurisdiction,
  system type, ...). Must describe the situation, not the chosen solution.
- `problem` — string naming the problem this pattern addresses.
- `solution` — dict describing the chosen solution.
- `alternatives_considered` — list of `{option, rejected_because, note}`,
  where `option` is another pattern's `pattern_id`.
- `grounded_in` — a SHACL shape id, or `null` if the pattern is design
  rationale only (not yet a checkable compliance rule).
- `provenance` — e.g. `consultant_proposal` vs. `regulatory_text`. Preserved
  as-is on the Pattern node; downstream compliance claims depend on this
  distinction, so never drop it.

## The context-collapsing check

Two patterns that solve the same problem in the same situation but choose
different solutions are alternatives to each other, and **must** produce an
identical `Context` node — otherwise a query like "what patterns exist for
this context" silently misses one of them.

`yaml_to_cypher.py` checks this before generating anything: for every
`alternatives_considered` pair (where both patterns have a top-level entry in
the file), it diffs their `context` dicts field by field. Any differing field
almost always means a `solution`-describing value was misclassified as
`context`. On a mismatch it prints a warning naming the offending field(s)
and **refuses to generate any Cypher** (non-zero exit) rather than silently
emitting two divergent `Context` nodes.

[`tests/patterns_broken.yaml`](tests/patterns_broken.yaml) is a fixture that
deliberately trips this: `SFD-001`/`SFD-002` are alternatives, but each
carries a `context.drainage_approach` field that actually restates its own
`solution.approach`. Run it through the script to see the check fire.

## Usage

```bash
pip install pyyaml

python pattern_layer/yaml_to_cypher.py pattern_layer/tests/patterns_valid.yaml > patterns.cypher
# then, e.g.: cat patterns.cypher | cypher-shell -u neo4j -p <password>

# self-test: the broken-context fixture must warn and exit non-zero
python pattern_layer/yaml_to_cypher.py pattern_layer/tests/patterns_broken.yaml
```

## Output: Cypher generation rules

- One `CREATE CONSTRAINT ... IS UNIQUE` on `Pattern.patternId`, emitted once.
- Every node creation is `MERGE`, never `CREATE` — safe to re-run after
  editing the YAML.
- `Pattern` node: `patternId` plus all scalar top-level fields (`source`,
  `orientation`, `provenance`, ...), plus `solution` flattened onto the same
  node with a `solution_` prefix. `solution` is a property bag on the
  pattern, not an independently reusable node in this schema.
- `Context` node: merged on a **content-derived key** (`contextKey`, a
  sha256 of the sorted-JSON context), not on the owning pattern's id — this
  is what makes identical contexts across different patterns collapse into
  one shared node. Linked via `(:Pattern)-[:APPLIES_IN]->(:Context)`.
- `Problem` node: merged on `name` (the `problem` string). Linked via
  `(:Pattern)-[:SOLVES]->(:Problem)`.
- `alternatives_considered`: the referenced pattern is `MERGE`d as a stub
  `Pattern` node (it may not have its own top-level entry yet if loading
  incrementally), linked via
  `(:Pattern)-[:CONSIDERED_ALTERNATIVE {rejectedBecause, note}]->(:Pattern)`.
- `grounded_in`, if non-null: `MERGE`s a `Shape {shapeId}` placeholder and
  links `(:Pattern)-[:GROUNDED_IN]->(:Shape)`. Doesn't fail if the shape
  doesn't exist yet in the target database — a later SHACL-shape load (see
  [`../scheme_layer/`](../scheme_layer/)) can enrich the placeholder.
- All string properties are Cypher-escaped (backslashes, then single quotes)
  before being embedded as literals — never raw string interpolation.
- `null`/missing fields are skipped entirely, never written as the literal
  string `"None"`/`"null"`.

## Files

| File | Role |
|---|---|
| `yaml_to_cypher.py` | YAML → Cypher (stdout); validates before generating |
| `tests/patterns_valid.yaml` | 3-entry worked example (two alternatives with identical context, one regulatory pattern grounded in a Scheme-layer SHACL shape) |
| `tests/patterns_broken.yaml` | Fixture that deliberately trips the context-collapsing check |
