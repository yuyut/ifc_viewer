# Scheme-layer extraction + SHACL validation pipeline

Extracts a domain-scoped subset of an IFC4 model, loads it into Neo4j as the
**Scheme layer** (project-specific IFC data), and independently validates it
against machine-readable SHACL constraints (the **Foundation layer**'s
compliance rules) via an RDF projection decoupled from the property graph.

Tested end-to-end against [`data/同層排水測試ifc.ifc`](../data/同層排水測試ifc.ifc)
(a same-floor drainage/vent model — 66 relevant elements, 2
`IfcDistributionSystem`s: DRAINAGE and VENT).

## Pipeline

```
<model>.ifc
    │  extract_scheme.py  (ifcopenshell)
    ▼
elements.csv  psets.csv  topology_edges.csv  system_membership.csv
    │                                              │
    │ load_scheme.cypher                           │ project_to_rdf.py (rdflib)
    ▼                                              ▼
   Neo4j                                      scheme.ttl (Tier 1 [+ Tier 2])
(property graph,                                    │  shapes_tier1.ttl
 for querying)                                       ▼
                                              validate.py (pyshacl)
                                                     │
                                                     ▼
                                       validation_report.csv (+ optional
                                       re-import into Neo4j as :Violation /
                                       :DataCompletenessWarning nodes)
```

The Neo4j graph and the RDF/SHACL validation are two independent consumers
of the same four CSVs — SHACL validation does not depend on Neo4j being up.

## Quick start

```bash
pip install ifcopenshell neo4j rdflib pyshacl

# 1. Extract the domain subset from the IFC file
python scheme_layer/extract_scheme.py "data/同層排水測試ifc.ifc" \
    --out-dir scheme_layer/output

# 2. (optional) Load into Neo4j — copy the 4 CSVs into Neo4j's import/
#    directory first, then run load_scheme.cypher (see below)

# 3. Project to RDF (Tier 1 only by default; add --tier2 for project psets)
python scheme_layer/project_to_rdf.py \
    --in-dir scheme_layer/output --out scheme_layer/output/scheme.ttl

# 4. Validate against the Tier-1 SHACL shapes
python scheme_layer/validate.py \
    --graph scheme_layer/output/scheme.ttl \
    --shapes scheme_layer/shapes_tier1.ttl \
    --out scheme_layer/output/validation_report.csv
```

On the sample file, step 4 reports **0 violations / 18 data-completeness
warnings** (47 DRAINAGE members total; 18 have no port connectivity in the
export and are correctly flagged as unverifiable rather than non-compliant).
`scheme_layer/tests/synthetic_severity_split.ttl` is a 3-node fixture that
exercises all three outcomes (Violation / compliant / Warning) directly —
run it through step 4 in place of `scheme.ttl` as a quick self-test of the
shape logic.

### Loading into Neo4j

```cmd
copy scheme_layer\output\*.csv <neo4j-import-dir>\
```

then run `scheme_layer/load_scheme.cypher` (e.g. `cat load_scheme.cypher |
cypher-shell -u neo4j -p <password>`, or paste into Neo4j Browser). It's
idempotent — re-running after a re-extraction just updates existing nodes.
The last block in that file imports `validation_report.csv` (produced by
step 4) as `:Violation` / `:DataCompletenessWarning` nodes linked to their
`:IfcElement` via `:HAS_FINDING`, so findings are queryable alongside the
graph. Run it after `validate.py`, once that CSV also exists in the import
directory.

This repo's `neo4j/docker-compose.yml` runs Neo4j Enterprise in Docker; see
the top-level [README.md](../README.md) for how to bring it up.

## What to change for a different IFC model / domain

| Parameter | Where | Sample-file value | What it controls |
|---|---|---|---|
| Relevant IFC classes | `extract_scheme.py --classes` | `IfcWasteTerminal IfcFlowTerminal IfcPipeSegment IfcPipeFitting` | Which element types get extracted at all. For HVAC: `IfcDuctSegment IfcDuctFitting IfcAirTerminal`. |
| Project Pset prefix | `extract_scheme.py --project-pset-pattern` | `^PSet_[A-Za-z0-9]+_` (matches this project's `PSet_TW_*`) | Which Psets are tagged `provenance=project-specific` in `psets.csv` and, in `--tier2` mode, projected into RDF. Every office/tool has its own custom-Pset convention — this must be re-pointed per project. |
| Standard Pset prefix | `extract_scheme.py --standard-pset-pattern` | `^Pset_` (buildingSMART convention) | Which Psets are tagged `provenance=standard`. Rarely needs changing. |
| System `predefinedType` values | `shapes_tier1.ttl` (`ex:DrainageSystemMember` / `ex:VentSystemMember`) | `DRAINAGE`, `VENT` | The two `IfcDistributionSystem.PredefinedType` values a reachability rule connects. `project_to_rdf.py` derives `ex:<PredefinedType.Capitalize>SystemMember` automatically for *every* value present in `system_membership.csv` — no code change needed there. To check a different pair (e.g. `WATERSUPPLY` → `FIREFIGHTING`), copy the three shapes in `shapes_tier1.ttl` and substitute the class names. |

Everything else (topology collapsing, RDF projection, SHACL engine
invocation, report parsing) is domain-agnostic and does not need editing.

## Design notes

**Why materialize direct topology edges instead of keeping ports?**
IFC models port-level connectivity as `element → port → port → element`
(`IfcRelConnectsPortToElement`/`IfcRelNests` for the element↔port hop,
`IfcRelConnectsPorts` for the port↔port hop). `extract_scheme.py` collapses
this into direct `element ↔ element` edges once, at extraction time, so
every downstream consumer (Neo4j queries, SHACL paths) works with a plain
element graph instead of re-deriving the port hop on every read.

**Why prefer `IfcDistributionSystem.PredefinedType` over a custom pset?**
It's a native, standards-based IFC4 construct that any authoring tool can
populate, unlike a project's custom system-classification property — which
is exactly the kind of thing that breaks the moment you point this pipeline
at a model from a different office. Tier-2 project Psets are still captured
(`psets.csv`, `--tier2` RDF projection) but kept out of the portable rules
in `shapes_tier1.ttl`.

**Tier 1 vs. Tier 2 — never blended.** `project_to_rdf.py::project_tier1`
projects only element identity/class, `connectedTo`, and
`memberOfSystem`/`predefinedType` (plus the derived `*SystemMember` types,
clearly marked as a projection-time convenience, not native IFC data).
`project_tier2` is a separate function, only runs with `--tier2`, and writes
into a distinct `tier2:` RDF namespace. `shapes_tier1.ttl` only ever
references the `ex:` (Tier 1) namespace — a shape needing project-specific
data would live in a separate `shapes_tier2_<project>.ttl`, never mixed in.

**Violation vs. Warning severity.** A single pass/fail reachability check
can't distinguish "genuinely disconnected from the vent system" from "this
element was never port-connected in the export" — and real IFC exports
routinely have incomplete port modeling for some elements (e.g. a fixture
assigned to a system group but never wired up with ports). `shapes_tier1.ttl`
splits these into two shapes per rule:
- `sh:Violation` — element has ≥1 `connectedTo` edge, but no path to the
  target system was found. Actionable non-compliance.
- `sh:Warning` — element has zero `connectedTo` edges. Not enough topology
  data to evaluate the rule; not a compliance failure.

`validate.py` calls `pyshacl.validate(..., advanced=True, allow_warnings=True)`
— `advanced` for the `sh:zeroOrMorePath`/`sh:qualifiedValueShape` composition
the shapes use, `allow_warnings` so a Warning-only result set still reports
`conforms=True` (warnings must never read as compliance failures).

**End-to-end traceability.** Every extracted row carries the source
`GlobalId`. `project_to_rdf.py` also stores it as a literal (`ex:globalId`)
on each element resource, independent of the URI's local name. `validate.py`
resolves each SHACL result's focus node back to that `GlobalId`, and walks
`sh:sourceShape` up to its nearest *named* shape (e.g.
`DrainageTopologyCompletenessShape`) rather than reporting an opaque blank
node — so every row in `validation_report.csv` answers all three questions:
which element, which rule, and whether it was a real violation or a
data-completeness gap.

## Files

| File | Role |
|---|---|
| `extract_scheme.py` | IFC → 4 CSVs |
| `load_scheme.cypher` | CSVs → Neo4j (idempotent), plus sanity queries and a validation-report import block |
| `project_to_rdf.py` | CSVs → RDF (Tier 1 by default, `--tier2` adds project Psets) |
| `shapes_tier1.ttl` | Portable SHACL reachability rules with the Violation/Warning severity split |
| `validate.py` | Runs pyshacl, produces a structured, traceable CSV report |
| `tests/synthetic_severity_split.ttl` | 3-node fixture exercising all three rule outcomes directly |
| `output/` | Generated CSVs/TTL/report (git-ignored; regenerate anytime) |
