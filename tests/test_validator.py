import pytest

from ifc_graphrag.query.validator import QueryValidator

V = QueryValidator(allowed_labels={"IfcNode", "IfcSlab"}, allowed_relationships={"VOIDS"})


@pytest.mark.parametrize("cypher", [
    "MATCH (n) CREATE (m:IfcSlab) RETURN m",
    "MATCH (n) MERGE (m:IfcSlab {uid: 'x'}) RETURN m",
    "MATCH (n) DELETE n RETURN 1",
    "MATCH (n) DETACH DELETE n RETURN 1",
    "MATCH (n) SET n.x = 1 RETURN n",
    "MATCH (n) REMOVE n.x RETURN n",
    "MATCH (n) WITH n DROP INDEX x RETURN n",
    "LOAD CSV FROM 'file:///x' AS row RETURN row",
    "MATCH (n) RETURN n; MATCH (m) RETURN m",
    "USE neo4j MATCH (n) RETURN n",
    "MATCH (n) CALL { USE `design-kb` MATCH (m) RETURN m } RETURN n",
    "MATCH (x:GroundTruth) RETURN x LIMIT 5",
])
def test_rejected(cypher):
    assert not V.validate(cypher, run_explain=False).is_valid


def test_read_only_accepted():
    r = V.validate("MATCH (o)-[:VOIDS]->(s:IfcSlab) RETURN s.uid LIMIT 10", run_explain=False)
    assert r.is_valid, r.errors
