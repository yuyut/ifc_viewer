"""
Query profiles: which graph schema, prompts and tools a query run may use.

GENERAL  the ifc_graphrag ingestion graph (sem_* enrichment, SchemaDictionary).
C4       the strict IFC-only graph from c4_graph/ (research condition C4),
         hard-locked to database `c4-ifc`.
C4_TEST  C4 behaviour on the synthetic fixture database `c4-test`, for
         automated tests only; never used for study results.

Everything the C4 profiles put in front of an LLM (prompts, tool
descriptions, schema text) must be free of the knowledge C4 is denied.
`assert_c4_clean()` checks a text against BANNED_C4_PATTERNS; tests run it
over every prompt the agent sends.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Callable, Optional

# Concepts C4 must not receive unless the user's own question contains them.
BANNED_C4_PATTERNS: tuple[str, ...] = (
    r"GroundTruth", r"\bPatterns?\b", r"\bPatternStage\b", r"\bIDSRule\b", r"\bIDSSpec\b", r"\bIDS\b",
    r"design-kb", r"team-graph", r"\bDesignConcept\b", r"\bConstructionMethod\b",
    r"\bsem_\w*", r"evidence_ifc", r"\bA300-\d+", r"§", r"\bGT_[A-Z_]+", r"\bSHACL\b",
)


def banned_terms_in(text: str, allowed_from_question: str = "") -> list[str]:
    """Banned patterns found in `text` that do not also occur in the question."""
    hits = []
    for pat in BANNED_C4_PATTERNS:
        rx = re.compile(pat, re.IGNORECASE)
        if rx.search(text) and not rx.search(allowed_from_question):
            hits.append(pat)
    return hits


def assert_c4_clean(text: str, question: str = "") -> None:
    hits = banned_terms_in(text, question)
    if hits:
        raise AssertionError(f"C4 isolation breach: {hits}")


C4_CYPHER_SYSTEM_PROMPT = """
You are a Cypher query generator for a Neo4j graph that stores IFC building models,
one IFC entity per node. Return exactly one read-only Cypher query. No markdown, no explanation.

Allowed: MATCH, OPTIONAL MATCH, WHERE, WITH, UNWIND, RETURN, ORDER BY, LIMIT, COUNT { }, EXISTS { }.
Forbidden: CREATE, MERGE, DELETE, DETACH DELETE, SET, REMOVE, DROP, LOAD CSV, CALL, USE, FOREACH.

Rules:
- Nodes carry the label :IfcNode plus their exact IFC class label (e.g. :IfcSlab). Use only
  labels and relationship types listed in the schema context.
- Entities are identified by uid ('<source_tag>:<GlobalId>'). GlobalId alone is not unique
  across source models. Always RETURN uid and source_tag for entities, and never merge or
  aggregate values from different source_tag values into one number without keeping source_tag.
- Relationships with derived = true were computed from geometry; return r.derived when you use one.
- Text matching: toLower(coalesce(x.Name, '')) CONTAINS toLower('...').
- IFC attributes are node properties (Name, LongName, ObjectType, PredefinedType, Elevation ...).
  Property sets: (x)-[:HAS_PSET]->(p:Pset)-[:HAS_PROP]->(pr:Property) with p.Name, pr.Name, pr.NominalValue.
- Storey membership: (st:IfcBuildingStorey)-[:CONTAINS|AGGREGATES*1..2]->(x).
- Use LIMIT 100 unless the query is a pure aggregation.
- In a RETURN with an aggregation, ORDER BY may only use returned columns.

Examples:
Q: How many slabs does each source model contain?
MATCH (s:IfcSlab) RETURN s.source_tag AS source_tag, count(s) AS slabs ORDER BY source_tag

Q: Which storeys contain both doors and slabs with openings?
MATCH (st:IfcBuildingStorey)-[:CONTAINS]->(s:IfcSlab)<-[:VOIDS]-(:IfcOpeningElement)
WHERE EXISTS { (st)-[:CONTAINS]->(:IfcDoor) }
RETURN DISTINCT st.uid AS uid, st.source_tag AS source_tag, st.Name AS storey LIMIT 100
""".strip()


C4_AGENT_SYSTEM_PROMPT = """
You answer questions about federated IFC building models stored in a graph, by calling tools.
The graph holds only what the IFC files contain, plus a few relationships derived from geometry
(flagged derived=true). Several source models (source_tag, e.g. an architectural and a
structural model) may describe the same building.

How to work:
- Call one tool at a time. Stop calling tools as soon as the results answer the question;
  then reply with the single word DONE. You have at most {max_calls} tool calls.
- Prefer a specific deterministic tool. Use generate_cypher only when no other tool can express
  the question.
- The files may name things in any language, and rarely in the words of the question.
  Before filtering by name, use list_values to see the values the files actually store
  (e.g. IfcSpace LongName, IfcFlowTerminal ObjectType), then choose the matching strings
  yourself and pass them as arguments. If a filter returns nothing, read the message: it
  says how many nodes of that class exist, so you can retry with a different string.
- Keep source_tag with every fact. If two source models disagree, keep both values.
- A count of 0 or an empty result means "not modelled in these files", not "does not exist".
- Only report values returned by tools. Do not introduce limits, requirements or pass/fail
  judgements that are not in the tool results or in the user's question.
""".strip()


C4_ANSWER_ADDENDUM = """
Additional rules for this graph:
- Keep each fact attached to its source model (source_tag / file). If source models report
  different values for the same thing, state both values and which model reports each; never pick one.
- Evidence flagged derived=true (e.g. nearest shaft-access-door distances, slab-under-space
  overlap, slab offsets relative to a storey) was computed from geometry. Say so when you use it.
  A shaft-access door is only a proxy location; do not call it a pipe, stack or riser.
- If the data does not contain what the question needs, say what is missing (e.g. no pipe
  segments, no port connections). "Not modelled" is not the same as "does not exist".
- Do not judge compliance or apply any limit or requirement that is not in the data or in the question.
""".strip()


@dataclass(frozen=True)
class QueryProfile:
    name: str
    locked_database: Optional[str]
    use_schema_dictionary: bool
    resolve_db_values: bool
    cypher_system_prompt: Optional[str]          # None -> LLMQueryGenerator default
    answer_addendum: str = ""
    schema_context: Optional[Callable] = None    # (driver, database, question) -> str
    enforce_isolation: bool = False
    research_evidence: bool = False              # results may be used in the study

    def resolve_database(self, requested: Optional[str]) -> str:
        if self.locked_database is None:
            return requested or "neo4j"
        if requested and requested != self.locked_database:
            raise ValueError(
                f"Profile {self.name} is locked to database {self.locked_database!r}; got {requested!r}.")
        return self.locked_database


def _c4_context(driver, database: str, question: str) -> str:
    from ifc_graphrag.query.c4_tools import c4_schema_context
    return c4_schema_context(driver, database)


GENERAL = QueryProfile(
    name="GENERAL", locked_database=None, use_schema_dictionary=True, resolve_db_values=True,
    cypher_system_prompt=None,
)

C4 = QueryProfile(
    name="C4", locked_database="c4-ifc", use_schema_dictionary=False, resolve_db_values=False,
    cypher_system_prompt=C4_CYPHER_SYSTEM_PROMPT, answer_addendum=C4_ANSWER_ADDENDUM,
    schema_context=_c4_context, enforce_isolation=True, research_evidence=True,
)

# Same behaviour as C4, bound to the synthetic fixture. Not study evidence.
C4_TEST = replace(C4, name="C4_TEST", locked_database="c4-test", research_evidence=False)

PROFILES = {p.name: p for p in (GENERAL, C4, C4_TEST)}
