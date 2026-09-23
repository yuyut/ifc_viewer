# C4 IFC graph builder

Builds the IFC graph for condition **C4 (IFC graph + general engineering
knowledge)** of the 黎孝好室 social-housing same-floor-drainage test, following
`社宅IFC測驗資料包_供建IFC_graph.docx` (2026-09-20). C4 sits between C1 (IFC
evidence only) and C3 (Pattern graph + IFC). The agent gets structured model
facts and topology, but no Pattern, GroundTruth or IDSRule grounding.

**Isolation rule.** The graph contains IFC content only. It goes into its own
Neo4j database (`c4-ifc`). `design-kb` and `team-graph` must never be loaded
into it. The builder does no name-based classification and uses no thresholds
(no 5 m, no 20–30 cm recess, no 25 cm cavity). Known model defects are loaded
exactly as they are in the files, because detecting them is one of the
checkpoints.

## Inputs

| Tag | File | Status on this machine |
|---|---|---|
| `AR` | `LXHS-HOCO-ARSTMEP_SHEET.ifc` (71.5 MB, federated architectural model) | **missing**. It is in the delivery zip (`黎孝-BIM模型_20260130.part1–3.rar`), not in `bs2026/LXHS-HOCO_FULL/` |
| `ST-A` | `LXHS-HOCO-ST_A棟_IFC4DTV.ifc` | loaded |
| `ST-B` | `LXHS-HOCO-ST_B棟_IFC4DTV.ifc` | loaded |

Do not use the pilot models (JC-20260408N, `PRJ01-ARC-A-Z00-ALL-M3-P01.ifc`,
`data/同層排水測試ifc.ifc`).

## Usage

```bash
# both batches of the experiment: AR only (9/09), then AR + ST (9/10)
python -m c4_graph.build --model AR=".../LXHS-HOCO-ARSTMEP_SHEET.ifc" --database c4-ifc-v1
python -m c4_graph.build --model AR=".../LXHS-HOCO-ARSTMEP_SHEET.ifc" \
                         --model ST-A=".../LXHS-HOCO-ST_A棟_IFC4DTV.ifc" \
                         --model ST-B=".../LXHS-HOCO-ST_B棟_IFC4DTV.ifc" --database c4-ifc

python -m c4_graph.verify --database c4-ifc     # compare with the package's published counts
```

- Neo4j credentials come from `.env` (`NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`).
  The database is created if it does not exist, which requires Enterprise
  (`neo4j/docker-compose.yml`).
- Reloading a tag replaces only that model. Derived relations are recomputed
  over the whole database after each load.
- `--no-derived` builds the pure-IFC graph. `--derive-only` only recomputes the
  derived relations.
  `--shaft-door-pattern` (default `管道間`) sets which doors are treated as shaft access doors.
- Build time for ST-A + ST-B: about 45 s, giving 110k nodes and 121k relationships.

## Querying it

Natural-language questions go through `IFCAgent`, a ≤4-step tool loop bound to
this database, not through `QueryEngine`:

```python
from ifc_graphrag.query.agent import IFCAgent
result = IFCAgent(driver).run("Which bathrooms overlap lowered structural slabs?")
```

It uses deterministic tools over the schema below (plus a validated Cypher
fallback), keeps `source_tag` on every fact, and marks derived geometry. See
"Phase 3 — C4 agent" in the [top-level README](../README.md).

[`queries.cypher`](queries.cypher) answers each item in the package's list of
questions the graph must be able to answer (Q0–Q9). It is a reference for
the builder only. The C4 agent is not given it.

## Graph model

One IFC entity becomes one node. One IFC relationship becomes one edge.

| IFC | Graph |
|---|---|
| file header | `(:SourceModel {source_tag, file_name, sha256, schema, view_definition, length_unit_to_m})-[:HAS_PROJECT]->(:IfcProject)` |
| every `IfcObjectDefinition` | `:IfcNode:<IfcClass>` with `uid`, `GlobalId`, `ifc_class`, `source_tag`, `step_id`, `Name`, `LongName`, `ObjectType`, `PredefinedType`, `Elevation` / `OverallWidth` / `OverallHeight` (raw, plus a `*_m` copy in metres) |
| `IfcTypeObject` | `:IfcNode:Type:<IfcClass>`. The family / type name is here |
| `IfcRelAggregates` / `IfcRelNests` | `AGGREGATES` / `NESTS` |
| `IfcRelContainedInSpatialStructure` | `(Storey or Space)-[:CONTAINS]->(element)` |
| `IfcRelVoidsElement` / `IfcRelFillsElement` | `(Opening)-[:VOIDS]->(element)` / `(element)-[:FILLS]->(Opening)` |
| `IfcRelDefinesByType` | `(element)-[:OF_TYPE]->(Type)` |
| `IfcRelDefinesByProperties`, type `HasPropertySets` | `-[:HAS_PSET]->(:Pset {Name})-[:HAS_PROP]->(:Property {Name, NominalValue, value_type})`. Quantities work the same way |
| `IfcRelSpaceBoundary` | `(Space)-[:BOUNDED_BY]->(element)` (0 in this delivery) |
| `IfcRelConnectsPortToElement` / `IfcRelConnectsPorts` | `(Port)-[:PORT_OF]->(element)` / `(Port)-[:CONNECTS_PORT]->(Port)` (0 in this delivery) |
| `IfcRelConnectsElements` | `CONNECTS {ifc_rel}` |
| `IfcRelAssignsToGroup`, material, classification | `IN_GROUP`, `HAS_MATERIAL {via}`, `CLASSIFIED_AS` |
| `IfcSite` compound angles | `RefLatitude` raw, plus `ref_latitude_deg` / `ref_longitude_deg` |
| `IfcGrid` | `UAxes_tags` / `VAxes_tags` |

Values computed with IfcOpenShell 0.8.5 (always in metres, world coordinates):

- `placement`: a point at the ObjectPlacement origin.
- `geo_min/max_{x,y,z}_m`, `geo_dx/dy/dz_m`, `geo_center`: the axis-aligned bounding box.
- `geo_status`: `ok`, `no_representation`, `failed` or `empty`.

No point clouds are stored.

### Keys: GlobalId is not unique across the delivery

`uid = "<source_tag>:<GlobalId>"`. **119 GlobalIds occur in both ST-A and
ST-B.** These include the `IfcSite` and every `IfcBuildingStorey` (for example,
`2ZCPX$SQX0lQlc2ile7Fmi` is both `(A棟)筏基` and `(B棟)筏基`). The package
suggests using GlobalId as the key, but merging on GlobalId alone would fuse
building A and building B. Use `uid`, and never merge on names.

### Derived relations (preprocessing to disclose)

[`derive.py`](derive.py). Every derived edge carries `derived: true`, and every
derived property starts with `drv_`:

- `drv_top_offset_from_storey_cm` / `drv_bottom_offset_from_storey_cm`:
  the position of the bounding box relative to the containing storey.
- `(Space | FlowTerminal | SanitaryTerminal)-[:NEAREST_SHAFT_DOOR {dist_m, dist_cm}]->(IfcDoor)`:
  the horizontal distance between placements, on the same storey.
- `(IfcSlab)-[:UNDER {overlap_m2, dz_m, cross_model}]->(IfcSpace)`: XY
  bounding-box overlap where the slab top is within 0.6 m of the space
  bottom. This is the ST↔AR federation step that the 9/10 run did not finish.
  Bounding boxes are axis-aligned, so the overlap is an upper bound.

These relations need AR (spaces, doors, terminals). With ST only, they
produce 0 edges.

## Recess measurement: the package's §8 figure needs re-checking

The package measures recess depth as *slab ObjectPlacement Z − storey
Elevation* and reports A 105/139 (−15×30, −20×60, −25×15) and B 47/68.
In these Revit DTV exports, the placement convention is **mixed**. For 122 of
159 A-building slabs (and 47 of 80 in B) the placement is on the slab's
**bottom** face. For those slabs, placement − elevation gives back the slab
thickness: the `(placement, top, thickness)` offsets are `(−15, 0, 15)`,
`(−20, 0, 20)` and `(−25, 0, 25)`. The A-building "recess histogram" matches
the thickness histogram.

Measured at the top face (`drv_top_offset_from_storey_cm`):

| | Slabs with top below storey level | Where |
|---|---|---|
| ST-A | 50 × −5 cm; 5 deep (−85 to −105 cm) | −5 cm on 3F–10F; deep ones on 1F/2F |
| ST-B | none on residential floors; 6 on 1F/B1F | — |

This agrees with the 9/17 expert deck ("沒有一間的結構板預留降板，138 間精確齊平").
It contradicts the §8 numbers and the 9/11 review slide ("局部降版早就設計進去了").
The 9/10 perturbation result for the recessed-slab verdict (C1: 8 undecided,
2 feasible) was driven by the §8 evidence, so it should be re-read with this
in mind.
`python -m c4_graph.verify` prints both measures side by side.

## Verification (ST-A + ST-B, 2026-09-22)

All 29 package checks match: element counts for §8, zero
spaces/doors/terminals/pipes, the London geo-reference (51.506, −0.127) in both
files, 0 port connections, 0 space boundaries, and 9 ST-B slabs without
geometry. The AR checks (§1: 956 spaces, 3,205 walls, 418 flow terminals,
40 shaft doors, 15,968 psets, 3 sites / 3 buildings, …) are defined but skipped
until the AR file is loaded.
