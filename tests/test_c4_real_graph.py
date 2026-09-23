"""
Read-only smoke checks on the real study graph `c4-ifc` (ST-A + ST-B until the
AR model is loaded). Deterministic tools only, no LLM. Skipped if c4-ifc is absent.
"""

import pytest

from ifc_graphrag.query.c4_tools import C4Tools


@pytest.fixture(scope="module")
def tools(driver):
    names = {r["name"] for r in driver.execute_query("SHOW DATABASES YIELD name", database_="system").records}
    if "c4-ifc" not in names:
        pytest.skip("c4-ifc not built")
    return C4Tools(driver, "c4-ifc")


@pytest.mark.parametrize("cls", ["IfcFlowTerminal", "IfcSanitaryTerminal", "IfcPipeSegment"])
def test_direct_fact_counts(tools, cls):
    out = tools.call("count_elements", {"ifc_class": cls})
    assert out.error is None and isinstance(out.records[0]["count"], int)


def test_site_coordinates_are_the_stored_london_values(tools):
    out = tools.call("find_elements", {"ifc_class": "IfcSite"})
    lats = {round(r["attributes"]["ref_latitude_deg"], 3) for r in out.records}
    assert lats == {51.506}
    assert {r["source_tag"] for r in out.records} >= {"ST-A", "ST-B"}


def test_shared_globalids_are_not_merged(tools):
    out = tools.call("list_storeys", {"name_contains_all": ["筏基"]})
    assert len({r["entity_key"] for r in out.records}) == len(out.records) >= 2
    assert len({r["global_id"] for r in out.records}) == 1   # same GlobalId, different source models


def test_no_port_connectivity(tools):
    out = tools.call("count_elements", {"ifc_class": "IfcDistributionPort"})
    assert out.records[0]["count"] == 0
