"""IFCAgent workflow on the synthetic c4-test fixture (software tests, not study evidence)."""

from fakes import FakeLLM, tool

from ifc_graphrag.query.agent import MAX_TOOL_CALLS, IFCAgent
from ifc_graphrag.query.c4_tools import GEOMETRY_ZERO_TOLERANCE_CM
from ifc_graphrag.query.profile import C4_TEST

AR, ST = "TEST-AR", "TEST-ST"
SP1 = "TEST-AR:2TESTARSPACE0000000SP1"
SP2 = "TEST-AR:2TESTARSPACE0000000SP2"
TOIL1 = "TEST-AR:2TESTARTERM000000TOIL1"
S1 = "TEST-ST:2TESTSTSLAB000000000S1"
SHARED_GID = "2TESTSTOREYB5F0000000A"


def make(driver, llm, **kw):
    return IFCAgent(driver, profile=C4_TEST, client=llm, **kw)


def test_single_tool_count_uses_one_call(driver, c4_test_db):
    llm = FakeLLM([tool("count_elements", ifc_class="IfcFlowTerminal")])
    r = make(driver, llm).run("How many IfcFlowTerminal elements are in the graph?")
    assert r.tool_call_count == 1
    assert [s.tool for s in r.tool_steps] == ["count_elements"]
    assert r.tool_steps[0].records[0]["count"] == 5
    assert r.tool_steps[0].records[0]["by_source_tag"] == [{"source_tag": AR, "count": 5}]
    assert r.status == "answered" and r.answer == "ANSWER"
    assert r.token_usage["llm_calls"] == 3          # 2 planner turns + 1 answer
    assert r.research_evidence is False
    assert any("synthetic test fixture" in w for w in r.warnings)


def test_absent_class_counts_zero_as_not_modelled(driver, c4_test_db):
    r = make(driver, FakeLLM([tool("count_elements", ifc_class="IfcPipeSegment")])).run(
        "How many IfcPipeSegment elements are in the graph?")
    step = r.tool_steps[0]
    assert step.error is None and step.records == [{"ifc_class": "IfcPipeSegment", "count": 0}]
    assert "not modelled" in step.message.lower() or "no ifcpipesegment is modelled" in step.message.lower()
    assert any("IfcPipeSegment" in m for m in r.missing_information)


def test_case_a_bathrooms_without_toilet_multi_step(driver, c4_test_db):
    llm = FakeLLM([
        tool("get_spaces", long_name_contains=["衛浴"], storey_name_contains_all=["B棟"]),
        tool("get_space_contents", entity_key=SP2),
    ])
    r = make(driver, llm).run("Which bathrooms in B building do not contain a toilet?")
    assert r.tool_call_count == 2
    spaces = r.tool_steps[0].records
    no_toilet = [s["entity_key"] for s in spaces
                 if not any("Toilet" in c.get("object_type", "") for c in s.get("contained", []))]
    assert no_toilet == [SP2]
    contents = r.tool_steps[1].records[0]["contained"]
    assert [c["object_type"] for c in contents] == ["PF_Sink"]
    ev = [e for e in r.evidence if e.entity_key == SP2]
    assert ev and ev[0].source_tag == AR and ev[0].source_filename == "TEST_AR_synthetic.ifc"
    # the matching strings are visible arguments in the trace, not hidden tool logic
    assert r.trace()[0]["arguments"]["long_name_contains"] == ["衛浴"]


def test_case_b_lowered_slabs_cross_model_and_derived(driver, c4_test_db):
    llm = FakeLLM([
        tool("get_spaces", long_name_contains=["衛浴"]),
        tool("get_overlapping_slabs", long_name_contains=["衛浴"], max_top_offset_cm=-GEOMETRY_ZERO_TOLERANCE_CM),
    ])
    r = make(driver, llm).run("Which bathrooms overlap lowered structural slabs?")
    step = r.tool_steps[1]
    assert step.derived is True
    assert [(x["space"]["entity_key"], x["slab"]["entity_key"]) for x in step.records] == [(SP1, S1)]
    row = step.records[0]
    assert row["slab_top_offset_from_storey_cm"] == -5.0
    assert row["cross_model"] is True
    assert row["space"]["source_tag"] == AR and row["slab"]["source_tag"] == ST
    assert set(r.source_models) == {AR, ST}
    assert any("derived from model geometry" in w for w in r.warnings)
    assert any("2 source models" in w for w in r.warnings)
    assert all(e.derived for e in r.evidence if e.step == 2)
    assert r.trace()[1]["arguments"]["max_top_offset_cm"] == -1.0   # threshold is an explicit argument


def test_case_c_drainage_connectivity_reports_missing_evidence(driver, c4_test_db):
    llm = FakeLLM([
        tool("get_space_contents", entity_key=SP1),
        tool("get_relationship_paths", entity_key=TOIL1,
             relationship_types=["PORT_OF", "CONNECTS_PORT", "NESTS", "IN_GROUP"]),
        tool("count_elements", ifc_class="IfcPipeSegment"),
    ])
    r = make(driver, llm).run("What evidence do we have about drainage connectivity for bathroom SP1?")
    assert r.tool_call_count == 3
    rel = r.tool_steps[1]
    assert rel.records[0]["related"] == []
    assert set(rel.meta["types_absent_from_graph"]) == {"PORT_OF", "CONNECTS_PORT", "NESTS", "IN_GROUP"}
    assert r.tool_steps[2].records[0]["count"] == 0
    joined = " ".join(r.missing_information)
    assert "PORT_OF" in joined and "IfcPipeSegment" in joined


def test_ambiguous_globalid_and_storey_names(driver, c4_test_db):
    llm = FakeLLM([
        tool("get_element", global_id=SHARED_GID),
        tool("get_element", global_id=SHARED_GID, source_tag=ST),
        tool("list_storeys", name_contains_all=["5F"]),
    ])
    r = make(driver, llm).run("What is storey 5F?")
    first, second, storeys = r.tool_steps
    assert "2 source models" in first.error
    assert {c["source_tag"] for c in first.records} == {AR, ST}      # candidates returned, nothing merged
    assert second.error is None and second.records[0]["entity_key"] == f"{ST}:{SHARED_GID}"
    assert len(storeys.records) == 3 and "(B棟)5F" in storeys.message


def test_conflicting_source_models_are_kept_side_by_side(driver, c4_test_db):
    llm = FakeLLM([tool("compare_slabs_across_models", source_tag_a=AR, source_tag_b=ST)])
    r = make(driver, llm).run("Where do AR and structural slab data disagree?")
    step = r.tool_steps[0]
    assert step.meta["GEOMETRY_ZERO_TOLERANCE_CM"] == GEOMETRY_ZERO_TOLERANCE_CM
    pairs = {(x["bbox_thickness_cm_a"], x["bbox_thickness_cm_b"]) for x in step.records}
    assert pairs == {(15.0, 20.0)}
    assert any("disagree" in w for w in r.warnings)


def test_shaft_door_proxy_is_flagged_derived(driver, c4_test_db):
    r = make(driver, FakeLLM([tool("get_nearest_shaft_door", entity_key=TOIL1)])).run(
        "What is the nearest shaft access door to toilet TOIL1?")
    row = r.tool_steps[0].records[0]
    assert row["derived"] is True and row["door_match_string"] == "管道間"
    assert abs(row["distance_m"] - 9.124) < 0.01
    assert any("proxy" in w for w in r.warnings)
    assert "proxy_note" in r.tool_steps[0].meta


def test_no_tool_match_uses_generated_cypher_fallback(driver, c4_test_db):
    cypher = ("MATCH (o:IfcOpeningElement)-[:VOIDS]->(s:IfcSlab) "
              "RETURN s.uid AS entity_key, s.source_tag AS source_tag LIMIT 10")
    llm = FakeLLM([tool("generate_cypher", question="Which slabs are voided by an opening?")], cypher=[cypher])
    agent = make(driver, llm)
    agent.engine._generator.client = llm
    r = agent.run("Which floors contain slabs with openings?")
    step = r.tool_steps[0]
    assert step.tool == "generate_cypher" and step.error is None
    assert step.records == [{"entity_key": "TEST-ST:2TESTSTSLAB000000000S2", "source_tag": ST}]
    assert step.cypher.startswith("MATCH")
    assert any("LLM-generated Cypher" in w for w in r.warnings)


def _node_count(driver):
    return driver.execute_query("MATCH (n) RETURN count(n) AS n", database_="c4-test").records[0]["n"]


def test_generated_write_cypher_is_rejected(driver, c4_test_db):
    before = _node_count(driver)
    llm = FakeLLM([tool("generate_cypher", question="delete everything")],
                  cypher=["MATCH (n) DETACH DELETE n RETURN count(n) AS c"])
    agent = make(driver, llm)
    agent.engine._generator.client = llm
    r = agent.run("Remove all nodes")
    assert r.tool_steps[0].error and r.tool_steps[0].record_count == 0
    assert _node_count(driver) == before


def test_generated_cypher_failing_validation_is_not_executed(driver, c4_test_db):
    llm = FakeLLM([tool("generate_cypher", question="list knowledge nodes")],
                  cypher=["MATCH (x:DesignNode) RETURN x.uid AS k LIMIT 5"])
    agent = make(driver, llm)
    agent.engine._generator.client = llm
    step = agent.run("list knowledge nodes").tool_steps[0]
    assert step.error and "Unknown node label" in step.error


def test_max_tool_call_limit(driver, c4_test_db):
    llm = FakeLLM([tool("count_elements", ifc_class="IfcSlab")], repeat_last=True)
    r = make(driver, llm).run("Keep counting slabs")
    assert r.tool_call_count == MAX_TOOL_CALLS == 4
    assert r.status == "max_tool_calls"
    assert any("maximum of 4 tool calls" in w for w in r.warnings)


def test_list_values_exposes_the_vocabulary_the_files_use(driver, c4_test_db):
    llm = FakeLLM([tool("list_values", ifc_class="IfcSpace", attribute="LongName"),
                   tool("get_spaces", long_name_contains=["衛浴"])])
    r = make(driver, llm).run("Which rooms are bathrooms?")
    values = {rec["value"] for rec in r.tool_steps[0].records}
    assert values == {"衛浴", "陽台"}
    assert r.tool_steps[0].records[0]["source_tag"] == AR
    assert len(r.tool_steps[1].records) == 4


def test_empty_filter_result_does_not_claim_the_class_is_absent(driver, c4_test_db):
    r = make(driver, FakeLLM([tool("get_spaces", long_name_contains=["bathroom"])])).run("Where are the bathrooms?")
    msg = r.tool_steps[0].message
    assert "5 IfcSpace node(s) exist" in msg and "list_values" in msg
    assert "is modelled" not in msg          # must not read as "no spaces exist"


def test_planner_rejection_is_retried_once(driver, c4_test_db):
    class Rejecting(FakeLLM):
        def _create(self, **kwargs):
            if "tools" in kwargs and not getattr(self, "_failed", False):
                self._failed = True
                raise RuntimeError("tool call validation failed: 'find_spaces' was not in request.tools")
            return super()._create(**kwargs)

    llm = Rejecting([tool("get_spaces", long_name_contains=["衛浴"])])
    r = make(driver, llm).run("Which bathrooms exist?")
    assert r.tool_call_count == 1 and r.status == "answered"
    assert any("retried once" in w for w in r.warnings)


def test_llm_endpoint_resolution(monkeypatch):
    from ifc_graphrag.query.agent import GROQ_BASE_URL, resolve_llm

    for var in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "GROQ_MODEL", "GROQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GROQ_MODEL", "groq-model")
    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    assert resolve_llm() == ("groq-model", GROQ_BASE_URL, "groq-key")

    # a local endpoint must never pick up the Groq model name or key
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LLM_MODEL", "qwen3:8b")
    assert resolve_llm() == ("qwen3:8b", "http://localhost:11434/v1", "ollama")
    assert resolve_llm(model="other") == ("other", "http://localhost:11434/v1", "ollama")


def test_llm_endpoint_resolution_via_custom_getenv():
    """The precedence logic works identically when driven by a lookup other
    than os.getenv (app.py passes its Streamlit-secrets-aware _cfg here) —
    this is the regression that shipped a retired model name to Streamlit."""
    from ifc_graphrag.query.agent import GROQ_BASE_URL, resolve_llm

    store = {"GROQ_MODEL": "openai/gpt-oss-120b", "GROQ_API_KEY": "gsk_x",
             "LLM_BASE_URL": "https://api.groq.com/openai/v1"}
    getenv = lambda k, d="": store.get(k, d) or d  # mirrors Streamlit app.py's _cfg signature
    assert resolve_llm(getenv=getenv) == ("openai/gpt-oss-120b", GROQ_BASE_URL, "gsk_x")

    # LLM_MODEL/LLM_API_KEY are absent (as in this project's .env/secrets.toml)
    # -- must not silently fall back to a hardcoded stale default anywhere.
    assert "llama-3.1-8b-instant" not in resolve_llm(getenv=getenv)


def test_config_from_env_uses_resolve_llm(monkeypatch):
    from ifc_graphrag.config import Config

    for var in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "GROQ_MODEL", "GROQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NEO4J_PASSWORD", "pw")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_x")
    cfg = Config.from_env()
    assert cfg.llm_model == "openai/gpt-oss-120b"
    assert cfg.llm_api_key == "gsk_x"


def test_invalid_arguments_and_unknown_tool_are_errors_not_crashes(driver, c4_test_db):
    llm = FakeLLM([tool("get_space_contents"), tool("get_regulations", topic="x")])
    r = make(driver, llm).run("?")
    assert "entity reference is required" in r.tool_steps[0].error
    assert "Unknown tool" in r.tool_steps[1].error
    assert r.status == "error"
