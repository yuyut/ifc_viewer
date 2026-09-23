"""
Writes GraphRecords into a dedicated Neo4j database.

C4 must not see design-kb / team-graph, so the graph lives in its own database
(default `c4-ifc`, Neo4j Enterprise). Re-loading a source tag first deletes
every node carrying that tag, so a model can be re-ingested without touching
the others in the federation.
"""

from __future__ import annotations

import re

from neo4j import Driver
from neo4j.spatial import CartesianPoint

from c4_graph.extract import GraphRecords

BATCH = 5000
POINT_PROPS = ("placement", "geo_center")
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _ident(name: str) -> str:
    if not _IDENT.match(name):
        raise ValueError(f"unsafe label/type: {name!r}")
    return f"`{name}`"


def _prep(props: dict) -> dict:
    out = {}
    for k, v in props.items():
        if v is None:
            continue
        if k in POINT_PROPS and isinstance(v, (tuple, list)):
            v = CartesianPoint(tuple(v))
        out[k] = v
    return out


def ensure_database(driver: Driver, database: str) -> None:
    driver.execute_query(f"CREATE DATABASE {_ident_db(database)} IF NOT EXISTS WAIT", database_="system")


def _ident_db(name: str) -> str:
    if not re.match(r"^[a-z][a-z0-9.-]{2,62}$", name):
        raise ValueError(f"unsafe database name: {name!r}")
    return f"`{name}`"


def ensure_schema(driver: Driver, database: str) -> None:
    stmts = [
        "CREATE CONSTRAINT ifcnode_uid IF NOT EXISTS FOR (n:IfcNode) REQUIRE n.uid IS UNIQUE",
        "CREATE INDEX ifcnode_globalid IF NOT EXISTS FOR (n:IfcNode) ON (n.GlobalId)",
        "CREATE INDEX ifcnode_source IF NOT EXISTS FOR (n:IfcNode) ON (n.source_tag)",
        "CREATE INDEX ifcnode_class IF NOT EXISTS FOR (n:IfcNode) ON (n.ifc_class)",
        "CREATE INDEX pset_name IF NOT EXISTS FOR (n:Pset) ON (n.Name)",
        "CREATE INDEX property_name IF NOT EXISTS FOR (n:Property) ON (n.Name)",
    ]
    for s in stmts:
        driver.execute_query(s, database_=database)


def run_autocommit(driver: Driver, database: str, query: str, **params) -> None:
    """`CALL { ... } IN TRANSACTIONS` is only allowed in an auto-commit
    transaction, which execute_query() does not use."""
    with driver.session(database=database) as session:
        session.run(query, **params).consume()


def delete_source(driver: Driver, database: str, source_tag: str) -> None:
    run_autocommit(
        driver, database,
        "MATCH (n:IfcNode {source_tag: $tag}) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 10000 ROWS",
        tag=source_tag,
    )


def load(driver: Driver, database: str, rec: GraphRecords) -> dict[str, int]:
    delete_source(driver, database, rec.source_tag)
    counts: dict[str, int] = {}
    for label_key, rows in rec.nodes.items():
        labels = ":".join(_ident(l) for l in label_key.split(":"))
        q = f"UNWIND $rows AS row CREATE (n:{labels}) SET n = row"
        for i in range(0, len(rows), BATCH):
            driver.execute_query(q, rows=[_prep(r) for r in rows[i:i + BATCH]], database_=database)
        counts[f"node:{label_key}"] = len(rows)
    for rel_type, rows in rec.rels.items():
        q = (f"UNWIND $rows AS row "
             f"MATCH (a:IfcNode {{uid: row.start}}) MATCH (b:IfcNode {{uid: row.end}}) "
             f"CREATE (a)-[r:{_ident(rel_type)}]->(b) SET r = row.props")
        for i in range(0, len(rows), BATCH):
            driver.execute_query(q, rows=rows[i:i + BATCH], database_=database)
        counts[f"rel:{rel_type}"] = len(rows)
    return counts
