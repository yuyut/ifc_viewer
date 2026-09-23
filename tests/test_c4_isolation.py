"""
C4 knowledge isolation: nothing the C4 agent shows an LLM may contain the
knowledge condition C4 is denied (Pattern / GroundTruth / IDS / regulations /
sem_* enrichment), unless the user's own question contains it; and every
database access stays on the profile's database.
"""

import json

import pytest
from fakes import FakeLLM, tool

from ifc_graphrag.query.agent import IFCAgent
from ifc_graphrag.query.c4_tools import c4_schema_context
from ifc_graphrag.query.engine import QueryEngine
from ifc_graphrag.query.profile import (
    C4, C4_AGENT_SYSTEM_PROMPT, C4_ANSWER_ADDENDUM, C4_CYPHER_SYSTEM_PROMPT, C4_TEST, GENERAL,
    assert_c4_clean, banned_terms_in,
)

SP1 = "TEST-AR:2TESTARSPACE0000000SP1"
TOIL1 = "TEST-AR:2TESTARTERM000000TOIL1"


class RecordingDriver:
    """Delegates to a real driver, recording every database it is asked to use."""

    def __init__(self, driver):
        self._d = driver
        self.databases = []

    def session(self, **kw):
        self.databases.append(kw.get("database"))
        return self._d.session(**kw)

    def execute_query(self, *args, **kw):
        self.databases.append(kw.get("database_"))
        return self._d.execute_query(*args, **kw)

    def __getattr__(self, name):
        return getattr(self._d, name)


def test_detector_catches_banned_concepts():
    assert banned_terms_in("CONSTRAINED_BY GroundTruth GT_MAINTAINABILITY")
    assert banned_terms_in("fails A300-14")
    assert banned_terms_in("use e.sem_material")
    assert banned_terms_in("a Pattern node")
    assert banned_terms_in("see §29-1")
    assert not banned_terms_in("door_match_string IfcSpace LongName")
    assert not banned_terms_in("Is there a Pattern node?", "Is there a Pattern node?")


@pytest.mark.parametrize("text", [C4_AGENT_SYSTEM_PROMPT, C4_CYPHER_SYSTEM_PROMPT, C4_ANSWER_ADDENDUM])
def test_static_c4_prompts_are_clean(text):
    assert_c4_clean(text)


def test_general_generator_prompt_would_fail_the_check():
    """Sanity check that the detector is not vacuous: the general-graph prompt teaches sem_*."""
    from ifc_graphrag.query.generator import LLMQueryGenerator
    g = LLMQueryGenerator(api_key="x")
    assert banned_terms_in(g._system_prompt())


def test_tool_schemas_and_schema_context_are_clean(driver, c4_test_db):
    agent = IFCAgent(driver, profile=C4_TEST, client=FakeLLM())
    assert_c4_clean(json.dumps(agent.tool_schemas, ensure_ascii=False))
    assert_c4_clean(c4_schema_context(driver, "c4-test"))
    names = " ".join(agent.tools.names).lower()
    for forbidden in ("pattern", "groundtruth", "ids", "regulation", "compliance", "repair"):
        assert forbidden not in names


@pytest.mark.parametrize("question,plan", [
    ("Which bathrooms overlap lowered structural slabs?",
     [tool("get_spaces", long_name_contains=["衛浴"]),
      tool("get_overlapping_slabs", long_name_contains=["衛浴"], max_top_offset_cm=-1)]),
    ("What evidence do we have about drainage connectivity for bathroom SP1?",
     [tool("get_space_contents", entity_key=SP1),
      tool("get_relationship_paths", entity_key=TOIL1),
      tool("get_nearest_shaft_door", entity_key=TOIL1)]),
    ("Summarise the model", [tool("get_model_summary"), tool("list_storeys")]),
])
def test_everything_sent_to_the_llm_is_clean(driver, c4_test_db, question, plan):
    llm = FakeLLM(plan)
    IFCAgent(driver, profile=C4_TEST, client=llm).run(question)
    assert banned_terms_in(llm.all_text(), question) == []


def test_generated_cypher_path_is_clean(driver, c4_test_db):
    llm = FakeLLM([tool("generate_cypher", question="slabs per storey")],
                  cypher=["MATCH (s:IfcSlab) RETURN s.source_tag AS source_tag, count(s) AS n"])
    agent = IFCAgent(driver, profile=C4_TEST, client=llm)
    agent.engine._generator.client = llm
    agent.run("How many slabs per source model?")
    assert any("Cypher query generator" in r["messages"][0]["content"] for r in llm.requests)
    assert banned_terms_in(llm.all_text()) == []


def test_terms_from_the_question_are_allowed(driver, c4_test_db):
    q = "Does this graph contain any Pattern or GroundTruth nodes?"
    llm = FakeLLM([tool("get_model_summary")])
    IFCAgent(driver, profile=C4_TEST, client=llm).run(q)
    assert banned_terms_in(llm.all_text(), q) == []


def test_every_database_access_uses_the_profile_database(driver, c4_test_db):
    rec = RecordingDriver(driver)
    llm = FakeLLM([tool("get_spaces", long_name_contains=["衛浴"]),
                   tool("get_overlapping_slabs", entity_key=SP1),
                   tool("generate_cypher", question="count slabs")],
                  cypher=["MATCH (s:IfcSlab) RETURN count(s) AS n"])
    agent = IFCAgent(rec, profile=C4_TEST, client=llm)
    agent.engine._generator.client = llm
    agent.run("Which slabs lie under bathroom SP1?")
    assert rec.databases and set(rec.databases) == {"c4-test"}


def test_profiles_are_locked_to_their_database(driver):
    with pytest.raises(ValueError):
        IFCAgent(driver, database="neo4j", profile=C4, client=FakeLLM())
    with pytest.raises(ValueError):
        IFCAgent(driver, database="c4-ifc", profile=C4_TEST, client=FakeLLM())
    with pytest.raises(ValueError):
        IFCAgent(driver, profile=GENERAL, client=FakeLLM())
    assert C4.resolve_database(None) == "c4-ifc"
    assert GENERAL.resolve_database("anything") == "anything"


def test_query_engine_refuses_general_routing_under_c4(driver, c4_test_db):
    engine = QueryEngine(driver, database="c4-test", llm_api_key="x", profile=C4_TEST)
    with pytest.raises(ValueError):
        engine.run("How many slabs?")
    with pytest.raises(ValueError):
        QueryEngine(driver, database="design-kb", llm_api_key="x", profile=C4)
