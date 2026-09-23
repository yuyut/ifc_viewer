"""
Checks the loaded C4 graph against the counts published in the evidence
package (社宅IFC測驗資料包, 2026-09-20: §1 for AR, §8 for ST-A / ST-B), so a
rebuilt graph can be shown to carry the same facts C1-C3 were given.

    python -m c4_graph.verify [--database c4-ifc]

Only checks for source tags present in the database are run. A mismatch is
reported, never "fixed": several package numbers are themselves under review
(see README, "Recess measurement").
"""

from __future__ import annotations

import argparse
import sys

from neo4j import GraphDatabase

from ifc_graphrag.config import Config

COUNT = "MATCH (n:IfcNode {source_tag: $tag}) WHERE n.ifc_class = $cls RETURN count(n) AS v"

# (tag, description, query, params, expected)
EXPECTED: list[tuple[str, str, str, dict, object]] = []


def _counts(tag: str, table: dict[str, int]) -> None:
    for cls, n in table.items():
        EXPECTED.append((tag, f"{cls} count", COUNT, {"cls": cls}, n))


_counts("ST-A", {"IfcColumn": 257, "IfcBeam": 781, "IfcSlab": 160, "IfcWall": 40, "IfcGrid": 19,
                 "IfcSpace": 0, "IfcDoor": 0, "IfcWindow": 0, "IfcFlowTerminal": 0, "IfcPipeSegment": 0})
_counts("ST-B", {"IfcColumn": 141, "IfcBeam": 431, "IfcSlab": 89, "IfcWall": 16, "IfcGrid": 16,
                 "IfcSpace": 0, "IfcDoor": 0, "IfcWindow": 0, "IfcFlowTerminal": 0, "IfcPipeSegment": 0})
_counts("AR", {"IfcSpace": 956, "IfcWall": 3205, "IfcSlab": 101, "IfcDoor": 877, "IfcFlowTerminal": 418,
               "IfcSanitaryTerminal": 0, "IfcPipeSegment": 0, "IfcPipeFitting": 0, "IfcSystem": 0,
               "IfcDistributionSystem": 0, "IfcCovering": 0, "IfcColumn": 0, "IfcBeam": 0,
               "IfcOpeningElement": 1375, "IfcGrid": 107, "IfcPropertySet": 15968, "IfcSite": 3,
               "IfcBuilding": 3, "IfcPropertySetTemplate": 0})

for _tag in ("AR", "ST-A", "ST-B"):
    EXPECTED += [
        (_tag, "IfcSite latitude (deg, London default)",
         "MATCH (s:IfcSite {source_tag: $tag}) RETURN round(min(s.ref_latitude_deg), 3) AS v", {}, 51.506),
        (_tag, "IfcSite longitude (deg, London default)",
         "MATCH (s:IfcSite {source_tag: $tag}) RETURN round(min(s.ref_longitude_deg), 3) AS v", {}, -0.127),
        (_tag, "port connections (IfcRelConnectsPorts)",
         "MATCH (a:IfcNode {source_tag: $tag})-[r:CONNECTS_PORT]->() RETURN count(r) AS v", {}, 0),
        (_tag, "space boundaries (IfcRelSpaceBoundary)",
         "MATCH (a:IfcNode {source_tag: $tag})-[r:BOUNDED_BY]->() RETURN count(r) AS v", {}, 0),
    ]

EXPECTED += [
    ("ST-B", "slabs whose geometry was lost on export (9/17 deck)",
     "MATCH (s:IfcSlab {source_tag: $tag}) WHERE s.geo_status <> 'ok' RETURN count(s) AS v", {}, 9),
    ("AR", "slab openings (IfcRelVoidsElement -> IfcSlab)",
     "MATCH (:IfcOpeningElement {source_tag: $tag})-[r:VOIDS]->(:IfcSlab) RETURN count(r) AS v", {}, 3),
    ("AR", "shaft access doors (ObjectType contains 管道間)",
     "MATCH (d:IfcDoor {source_tag: $tag}) WHERE d.ObjectType CONTAINS '管道間' OR "
     "EXISTS { (d)-[:OF_TYPE]->(t) WHERE t.Name CONTAINS '管道間' } RETURN count(d) AS v", {}, 40),
    ("AR", "elements contained in an IfcSpace (package: 254 rels)",
     "MATCH (:IfcSpace {source_tag: $tag})-[r:CONTAINS]->() RETURN count(r) AS v", {}, None),
]

# Recess: the package's 9/10 figure (A 105/139, B 47/68) was measured as
# placement.z - storey elevation. Reported side by side with the bbox-top
# measure; expected=None marks an informational row.
for _tag in ("ST-A", "ST-B"):
    EXPECTED += [
        (_tag, "slabs with placement.z below storey (9/10 method)",
         "MATCH (st:IfcBuildingStorey)-[:CONTAINS]->(s:IfcSlab {source_tag: $tag}) "
         "WHERE s.placement.z < st.placement.z - 0.01 RETURN count(s) AS v", {}, None),
        (_tag, "slabs with TOP face below storey (drv_top_offset < -1 cm)",
         "MATCH (s:IfcSlab {source_tag: $tag}) WHERE s.drv_top_offset_from_storey_cm < -1 RETURN count(s) AS v",
         {}, None),
        (_tag, "slabs whose placement.z is on the bottom face (of slabs with geometry)",
         "MATCH (s:IfcSlab {source_tag: $tag}) WHERE s.geo_status = 'ok' "
         "RETURN toString(count(CASE WHEN abs(s.placement.z - s.geo_min_z_m) < 0.005 THEN 1 END)) "
         "+ ' / ' + toString(count(s)) AS v", {}, None),
    ]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--database", default="c4-ifc")
    args = ap.parse_args()
    cfg = Config.from_env()
    driver = GraphDatabase.driver(cfg.neo4j_uri, auth=(cfg.neo4j_user, cfg.neo4j_password),
                                  notifications_min_severity="OFF")
    try:
        tags = {r["t"] for r in driver.execute_query(
            "MATCH (m:SourceModel) RETURN m.source_tag AS t", database_=args.database).records}
        print(f"database {args.database}: source tags {sorted(tags)}")
        fails = 0
        for tag, desc, q, params, expected in EXPECTED:
            if tag not in tags:
                continue
            v = driver.execute_query(q, tag=tag, **params, database_=args.database).records[0]["v"]
            if expected is None:
                status = "info"
            else:
                status = "ok" if v == expected else "MISMATCH"
                fails += status == "MISMATCH"
            exp = "" if expected is None else f"(package: {expected})"
            print(f"  {status:8} [{tag}] {desc}: {v} {exp}")
        missing = {"AR", "ST-A", "ST-B"} - tags
        if missing:
            print(f"not loaded, checks skipped: {sorted(missing)}")
        print(f"{fails} mismatch(es)")
        sys.exit(1 if fails else 0)
    finally:
        driver.close()


if __name__ == "__main__":
    main()
