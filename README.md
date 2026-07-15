# IFC GraphRAG

Natural language querying over IFC building models, backed by a Neo4j graph.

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
ifc_graphrag/query/classifier.py
    count | list | property_filter | quantity_query |
    material_query | spatial_storey_query | fuzzy_semantic_query | hybrid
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
result + provenance (material, confidence, source)
```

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
    ├── classifier.py      — IntentClassifier: rule-based + LLM fallback intent detection
    ├── generator.py       — LLMQueryGenerator: resolves DB values, generates Cypher
    ├── validator.py       — QueryValidator: safety checks before execution
    ├── engine.py          — QueryEngine: orchestrates the full pipeline
    ├── schema_dictionary.py — static IFC semantic mappings (English/Chinese → IFC concepts)
    └── schema_retriever.py  — fetches live DB schema and sem_* vocabularies; caches to .schema_cache.json
```

`GRAPH_LABELS` is derived from `IFCParser.CATEGORY_MAP`, so adding a new element type to the parser automatically allows it in the validator, builder, and loader.

`.schema_cache.json` is written by `SchemaRetriever` after querying Neo4j (TTL: 30 min). It is deleted automatically after ingestion so the next query sees a fresh schema. Safe to delete manually at any time.

---

**Not yet built:**
- `embedding_index.py` — vector index for fuzzy/similarity queries; fuzzy questions currently fall back to `sem_*` fields and fail if those aren't populated
- `answer_generator.py` — natural language summaries with provenance over query results

---

## TODO

- [ ] Implement `embedding_index.py` for fuzzy/similarity queries (see fuzzy fallback in `query/engine.py`)
- [ ] Implement `answer_generator.py` to turn raw query results into natural language with provenance
- [ ] Add Chinese synonyms to `ELEMENT_LABEL_MAP` and `MATERIAL_TERMS` in `query/schema_dictionary.py` — currently English-only, the LLM compensates but the rule-based layer misses e.g. `牆`, `梁`, `混凝土`
- [ ] When adding a new type to `CATEGORY_MAP` in `ingestion/parser.py`, add its natural language synonyms to `ELEMENT_LABEL_MAP` in `query/schema_dictionary.py` (`GRAPH_LABELS` is now derived automatically)
- [ ] If the graph schema changes (new relationships, renamed labels), update `ALLOWED_RELATIONSHIPS` and the Cypher hint snippets in `get_relevant_context()`
