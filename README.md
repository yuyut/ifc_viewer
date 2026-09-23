# IFC GraphRAG

Natural language querying over IFC building models, backed by a Neo4j graph.
Part of a broader five-layer BIM knowledge framework (Foundation, Product,
Construction, Application, Scheme); this repo currently implements three of
those pipelines, each self-contained with its own README:

| Pipeline | Layer(s) | What it does |
|---|---|---|
| [`ifc_graphrag/`](ifc_graphrag/) (this README) | Application | Parses a full IFC model into Neo4j with inferred `sem_*` semantic fields, and answers natural-language questions over it. |
| [`scheme_layer/`](scheme_layer/README.md) | Scheme, Foundation | Extracts a domain-scoped subset of an IFC4 model (elements, psets, topology, system membership) into Neo4j, and separately projects it to RDF for SHACL-based compliance checking (e.g. "does every DRAINAGE fixture reach a VENT"), with a Violation-vs-Warning severity split so incomplete export data isn't reported as non-compliance. |
| [`pattern_layer/`](pattern_layer/README.md) | Product (design rationale) | Compiles a YAML file of design patterns (situation → problem → chosen solution vs. rejected alternatives) into Cypher for Neo4j, with a validation pass that catches alternatives whose `context` was accidentally written to include solution-specific details. |
| [`c4_graph/`](c4_graph/README.md) | Scheme (IFC only) | Strict IFC → Neo4j builder for experiment condition C4: one IFC entity per node, keyed by `source_tag:GlobalId`, bounding boxes, derived relations flagged `derived: true`, and a verifier that checks the graph against the evidence package's published counts. |

`scheme_layer/` and `pattern_layer/` link together via `Pattern-[:GROUNDED_IN]->Shape`
(a placeholder Neo4j node keyed by SHACL shape id) — a pattern's rationale
can point at the compliance rule it's grounded in, without either pipeline
depending on the other to run.

### Research context: the C1–C4 knowledge-form experiment

The research project (開源 AI × BIM 建築產業數位知識供應鏈) tests whether the form
of knowledge given to an AI changes what it can check and trace. The task,
model and IFC evidence stay fixed. The case is the feasibility of three
same-floor drainage methods for the 141 bathrooms of the 黎孝好室
social-housing project. Only the knowledge form changes:

| Condition | Knowledge given to the agent |
|---|---|
| C1 | IFC evidence pack only |
| C2 | evidence pack + prose documents |
| C3 | evidence pack + the team's Pattern graphs `design-kb` / `team-graph` (Neo4j export 2026-09-22) |
| **C4** | **IFC graph (`c4_graph/`, database `c4-ifc`) + general engineering knowledge**, no Patterns / GroundTruth / IDS rules |

The C4 graph must stay IFC-only. For that reason `ifc_graphrag/` ingestion,
which adds keyword/regex `sem_*` inferences, is not used for it. The pattern
graphs are also never loaded into `c4-ifc`.

Questions against the C4 graph go through `IFCAgent` (see
[Phase 3](#phase-3--c4-agent-multi-step)), not `QueryEngine`.

The real `team-graph` schema differs from `pattern_layer/`. Patterns are
`DesignConcept` (L4), `ConstructionMethod` (L3) and `Product` (L2) nodes with
context/problem/solution as properties. `REALIZED_BY {status, reject_reason}`
links patterns to patterns, and `CONSTRAINED_BY` links a pattern to its
`GroundTruth` (L1). See [`pattern_layer/README.md`](pattern_layer/README.md).

Building the C4 graph also surfaced a problem with the evidence package
itself: its §8 recess-depth figure (slab ObjectPlacement Z − storey
Elevation) is measured from the wrong face on most A-building slabs, so it
mostly reports slab *thickness*, not recess. Measuring from the top face
instead shows almost no recessed slabs — agreeing with the 9/17 expert deck
and contradicting §8 and the 9/11 review slide. See
["Recess measurement" in `c4_graph/README.md`](c4_graph/README.md#recess-measurement-the-packages-8-figure-needs-re-checking).

## How it works

### Phase 1 — Ingestion

```
data/FG_Y26_AR.ifc
    │
    ▼
ifc_graphrag/ingestion/parser.py
    elements: name, ifc_type, properties, quantities, materials, storeys
    │
    ▼
ifc_graphrag/ingestion/enricher.py
    pset attributes  (IsExternal, LoadBearing, FireRating)
    regex extraction (15cm → thickness_mm=150)
    keyword lookup   (RC → reinforced_concrete, 外牆 → is_external=True)
    output: sem_material, sem_thickness_mm, sem_is_external, ...
            + confidence score + provenance source + conflict flag
    │
    ▼
ifc_graphrag/ingestion/builder.py + loader.py
    nodes: Wall, Beam, Slab, Column, Door, Window, Storey, Material, ...
    rels:  HAS_MATERIAL, HAS_PROPERTY, HAS_QUANTITY,
           CONTAINS, BOUNDED_BY, HAS_OPENING, FILLS_OPENING
```

### Phase 2 — Query

```
user question (any language)
    │
    ▼
ifc_graphrag/query/tool_router.py + tools.py
    LLM tool-calling: find_elements | count_elements | get_model_summary |
    get_element | get_relationship_paths
    (falls back to Cypher generation below when no tool fits)
    │
    ▼
ifc_graphrag/query/schema_dictionary.py + schema_retriever.py
    static IFC semantic hints + live DB schema, sem_* vocabularies
    │
    ▼
ifc_graphrag/query/engine.py → resolve_db_values()
    candidates: {
      "Element.sem_material": ["concrete", "reinforced_concrete", ...],
      "Material.name":        ["混凝土", "混凝土，現場澆注", ...],
    }
    │
    ▼
ifc_graphrag/query/generator.py → generate_cypher()
    prefers sem_* fields over graph traversal:

      MATCH (w:Wall)
      WHERE w.sem_material IN ['concrete', 'reinforced_concrete']
      RETURN w.name, w.sem_material, w.sem_material_conf
      ORDER BY w.sem_material_conf DESC LIMIT 50

    falls back to HAS_MATERIAL / HAS_PROPERTY when sem_* absent
    │
    ▼
ifc_graphrag/query/validator.py
    forbidden keywords, valid labels/relationships, LIMIT, Neo4j EXPLAIN
    │
    ▼
ifc_graphrag/query/answer_generator.py
    grounded natural-language answer + provenance (material, confidence, source)
```

### Phase 3 — C4 agent (multi-step)

For the C4 graph, `QueryEngine`'s single-tool routing is replaced by a small
agent loop. `QueryEngine.run()` refuses a C4 profile and points here.

```
user question
    │
    ▼
ifc_graphrag/query/agent.py → IFCAgent.run()          profile: C4 → database c4-ifc
    │
    ├─▶ LLM picks ONE tool (or answers)               ≤ MAX_TOOL_CALLS = 4
    │       ifc_graphrag/query/c4_tools.py
    │       list_values | count_elements | find_elements | list_storeys |
    │       get_storey_contents | get_spaces | get_space_contents |
    │       get_element | get_properties | find_by_property |
    │       get_relationship_paths | get_nearest_shaft_door | find_slabs |
    │       get_overlapping_slabs | compare_slabs_across_models |
    │       get_model_summary
    │       └─ generate_cypher → QueryEngine.run_generated_cypher()
    │             (generate → QueryValidator → execute; read-only)
    │
    ◀─┘ structured result → LLM decides: enough evidence, or another tool?
    │
    ▼
answer_generator.py → generate_from_steps()
    one grounded answer over all steps; keeps source_tag per fact,
    marks derived geometry, reports what is missing
    │
    ▼
AgentResult: answer, evidence, tool_steps, tool_call_count, source_models,
             warnings, status, token_usage, trace()
```

```python
from ifc_graphrag.query.agent import IFCAgent

agent = IFCAgent(driver)                       # profile C4, database c4-ifc
result = agent.run("Which bathrooms overlap lowered structural slabs?")
print(result.answer)
for step in result.trace():
    print(step["step"], step["tool"], step["record_count"])
```

**What the C4 profile guarantees** (`ifc_graphrag/query/profile.py`):

- the database is hard-locked to `c4-ifc`; passing another name raises;
- no `sem_*` context, no static `SchemaDictionary`, no value resolution —
  schema hints come from the live C4 graph only;
- prompts, tool descriptions and schema text are checked against
  `BANNED_C4_PATTERNS` at agent construction, so Pattern / GroundTruth / IDS /
  regulation / `sem_*` concepts cannot reach the LLM unless the user's own
  question contains them;
- tools carry no classification vocabulary and no domain thresholds: search
  strings (`衛浴`, `PF_Toilet`) and bounds (`max_top_offset_cm`) are arguments
  chosen by the agent and recorded in the trace. `list_values` exposes the
  strings the files actually use, so the agent does not have to guess the
  model's language;
- the only built-in numbers are `GEOMETRY_ZERO_TOLERANCE_CM` and
  `SLAB_PAIRING_Z_TOLERANCE_M`, reported in each result's `meta`;
- derived relationships stay distinguishable (`derived: true`), and facts keep
  their `source_tag`: conflicting values from AR and ST are reported side by
  side, never merged.

### Tests

```bash
pip install pytest
python -m pytest tests -q        # needs the Neo4j container running
```

Agent tests use a scripted fake LLM (no network) and a synthetic fixture
database `c4-test`, built and dropped per session by `tests/c4_fixture.py`.
That fixture exists only because the AR model is not available yet; its nodes
are tagged `TEST-AR` / `TEST-ST` and **must never be used as study evidence**.
`tests/test_c4_isolation.py` asserts that everything sent to the LLM is free of
C4-forbidden concepts and that every database access stays on the profile's
database.

---

## Semantic fields

Each element node carries inferred attributes alongside raw IFC data:

| Field | Example | Confidence | Source |
|---|---|---|---|
| `sem_material` | `reinforced_concrete` | 0.82 | `keyword:name` |
| `sem_is_external` | `true` | 1.0 | `pset:IsExternal` |
| `sem_is_load_bearing` | `false` | 1.0 | `pset:LoadBearing` |
| `sem_thickness_mm` | `150.0` | 0.85 | `regex:name` |
| `sem_section_width_mm` | `750.0` | 0.85 | `regex:name` |
| `sem_section_depth_mm` | `850.0` | 0.85 | `regex:name` |
| `sem_fire_rating` | `EI60` | 1.0 | `pset:FireRating` |
| `sem_reference_type` | `RC_外牆_15cm` | 0.95 | `pset:Reference` |

Every `sem_*` field has a `sem_*_conf` (0–1), `sem_*_src` (provenance), and optionally `sem_*_conflict` when evidence sources disagree.

---

## Graph schema

```
(:Storey)-[:CONTAINS]->(:Wall|Beam|Slab|Column|Door|Window|Stair|Railing)
(:Element)-[:HAS_MATERIAL]->(:Material)
(:Element)-[:HAS_PROPERTY]->(:Property)
(:Element)-[:HAS_QUANTITY]->(:Quantity)
(:Element)-[:HAS_OPENING]->(:Opening)
(:Element)-[:FILLS_OPENING]->(:Opening)
(:Space)-[:BOUNDED_BY]->(:Wall)
(:Element)-[:CONNECTED_TO]->(:Element)
```

---

## Setup

### Create Virtual Enviroment

```cmd
python -m venv .venv
call .venv\Scripts\activate.bat
pip install -r requirements.txt
```

PowerShell (`activate.bat` is cmd-only and silently no-ops in PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If activation is blocked by the execution policy, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.

### Create `.env`:

#### Using Groq

```dotenv
LLM_API_KEY=your_LLM_API_KEY
LLM_MODEL=llama-3.1-8b-instant
LLM_BASE_URL=https://api.groq.com/openai/v1

NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
NEO4J_DATABASE=neo4j
```

#### Using Ollama

```dotenv
# ── Neo4j ──────────────────────────────────
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
NEO4J_DATABASE=neo4j

# ── Ollama ─────────────────────────────────
LLM_MODEL=gemma4:latest
LLM_BASE_URL=http://localhost:11434/v1/
LLM_API_KEY=ollama
```

### Configuring Neo4j (Docker)

#### Simple

This is the simplest method to get neo4j up and running, but it uses the community build, which limits you to a single user graph database name neo4j

```bash
docker run --name ifc-neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/your_password \
  neo4j:latest
```

#### Enterprise

This is a slightly more complicated configuration, using enterprise build of neo4j, which allows for multiple user graph databases.

Configure `neo4j_auth.txt` before running the following command

```cmd
cd neo4j
docker compose up -d
```

---

## Usage

**Streamlit UI:**

```bash
streamlit run app.py
```

OR simply run `start.bat`

**Ingest from the CLI:**

```bash
python -m ifc_graphrag.ingestion.loader
```

**Query programmatically:**

```python
from neo4j import GraphDatabase
from ifc_graphrag.config import Config
from ifc_graphrag.query.engine import QueryEngine

cfg = Config.from_env()
driver = GraphDatabase.driver(cfg.neo4j_uri, auth=(cfg.neo4j_user, cfg.neo4j_password))
engine = QueryEngine(driver=driver, database=cfg.neo4j_database,
                     llm_model=cfg.llm_model, llm_base_url=cfg.llm_base_url,
                     llm_api_key=cfg.llm_api_key)

result = engine.run("Which walls use concrete?")
print(result.cypher)
for row in result.records[:5]:
    print(row)
```

**Smoke-test individual modules:**

```bash
python -m ifc_graphrag.query.generator
python -m ifc_graphrag.ingestion.enricher
```

---

## Package structure

```
ifc_graphrag/
├── config.py              — Config dataclass, reads all settings from .env
├── constants.py           — GRAPH_LABELS and RELATIONSHIP_TYPES (single source of truth)
├── ingestion/
│   ├── parser.py          — IFCParser: parses IFC into structured dicts
│   ├── enricher.py        — SemanticEnricher: infers material, dimensions, structural attrs
│   ├── builder.py         — IFCGraphBuilder: converts parsed data into node/rel format
│   └── loader.py          — Neo4jLoader: writes graph to Neo4j, creates constraints/indexes
└── query/
    ├── profile.py         — QueryProfile GENERAL / C4 / C4_TEST: database lock, prompts, isolation check
    ├── agent.py           — IFCAgent: ≤4-step tool loop over the C4 graph, AgentResult + trace
    ├── c4_tools.py        — deterministic tools for the C4 :IfcNode:<IfcClass> schema
    ├── tool_router.py     — ToolRouter: LLM picks a typed tool from tools.py (general graph)
    ├── tools.py           — find/count elements, model summary, element detail, relationship paths
    ├── answer_generator.py — AnswerGenerator: grounded NL answer over query results
    ├── classifier.py      — IntentClassifier (legacy keyword-based intent detection)
    ├── generator.py       — LLMQueryGenerator: resolves DB values, generates Cypher
    ├── validator.py       — QueryValidator: safety checks before execution
    ├── engine.py          — QueryEngine: orchestrates the full pipeline
    ├── schema_dictionary.py — static IFC semantic mappings (English/Chinese → IFC concepts)
    └── schema_retriever.py  — fetches live DB schema and sem_* vocabularies; caches to .schema_cache.json
```

`GRAPH_LABELS` is derived from `IFCParser.CATEGORY_MAP`, so adding a new element type to the parser automatically allows it in the validator, builder, and loader.

`.schema_cache.<database>.json` is written by `SchemaRetriever` after querying Neo4j (TTL: 30 min), one file per database, and a cache is ignored unless its recorded database matches. It is deleted automatically after ingestion so the next query sees a fresh schema. Safe to delete manually at any time.

---

**Not yet built:**
- `embedding_index.py` — vector index for fuzzy/similarity queries; fuzzy questions currently fall back to `sem_*` fields and fail if those aren't populated

---

## TODO

- [ ] C4: obtain `LXHS-HOCO-ARSTMEP_SHEET.ifc` (AR model; it is not in `bs2026/LXHS-HOCO_FULL/`), load it with `c4_graph.build`, and rerun `c4_graph.verify`
- [ ] C4: report the recess-measurement issue (see [`c4_graph/README.md`](c4_graph/README.md)) to the evidence-package author before the C4 batch 2 is scored
- [ ] Implement `embedding_index.py` for fuzzy/similarity queries (see fuzzy fallback in `query/engine.py`)
- [ ] Add Chinese synonyms to `ELEMENT_LABEL_MAP` and `MATERIAL_TERMS` in `query/schema_dictionary.py` — currently English-only, the LLM compensates but the rule-based layer misses e.g. `牆`, `梁`, `混凝土`
- [ ] When adding a new type to `CATEGORY_MAP` in `ingestion/parser.py`, add its natural language synonyms to `ELEMENT_LABEL_MAP` in `query/schema_dictionary.py` (`GRAPH_LABELS` is now derived automatically)
- [ ] If the graph schema changes (new relationships, renamed labels), update `ALLOWED_RELATIONSHIPS` and the Cypher hint snippets in `get_relevant_context()`
