"""
Derived (non-IFC-native) preprocessing, run as Cypher over the loaded graph.

The data package allows derived relations if they are marked and disclosed:
every relationship written here has `derived: true`, every node property is
prefixed `drv_`. Run `python -m c4_graph.build ... --no-derived` to produce the
pure-IFC graph instead, or `clear()` to strip derivations from an existing one.

Nothing here encodes pattern / ground-truth thresholds (no 5 m, no 20-30 cm
recess, no 25 cm cavity): it only precomputes geometry the agent could compute
itself from the stored coordinates.
"""

from __future__ import annotations

from neo4j import Driver

from c4_graph.load import run_autocommit

# Access doors to the pipe shafts are the only proxy for riser location in the
# AR model (type name HOC-DOR_SGL_管道間). Matched against ObjectType, Name and
# the type's Name; override per model.
DEFAULT_SHAFT_DOOR_PATTERN = "管道間"

CLEAR = [
    "MATCH ()-[r {derived: true}]->() CALL (r) { DELETE r } IN TRANSACTIONS OF 10000 ROWS",
    """MATCH (n:IfcNode) WHERE n.drv_storey_uid IS NOT NULL
       CALL (n) { REMOVE n.drv_storey_uid, n.drv_top_offset_from_storey_cm,
                  n.drv_bottom_offset_from_storey_cm } IN TRANSACTIONS OF 10000 ROWS""",
]

# Vertical position of every element relative to the storey it is contained
# in, from the geometry bounding box (NOT from ObjectPlacement: in the Revit
# exports of this project a slab's placement sits on its bottom face, so
# placement.z - storey elevation returns the slab thickness, not a recess).
STOREY_OFFSETS = """
MATCH (st:IfcBuildingStorey)-[:CONTAINS]->(e:IfcNode)
WHERE e.geo_status = 'ok' AND st.placement IS NOT NULL
SET e.drv_storey_uid = st.uid,
    e.drv_top_offset_from_storey_cm = round((e.geo_max_z_m - st.placement.z) * 100, 1),
    e.drv_bottom_offset_from_storey_cm = round((e.geo_min_z_m - st.placement.z) * 100, 1)
"""

NEAREST_SHAFT_DOOR = """
MATCH (st:IfcBuildingStorey)-[:CONTAINS]->(d:IfcDoor)
WHERE d.placement IS NOT NULL
  AND (coalesce(d.ObjectType, '') CONTAINS $pat OR coalesce(d.Name, '') CONTAINS $pat
       OR EXISTS { (d)-[:OF_TYPE]->(t) WHERE coalesce(t.Name, '') CONTAINS $pat })
WITH st, collect(d) AS doors
MATCH (st)-[:CONTAINS|AGGREGATES*1..2]->(x)
WHERE (x:IfcFlowTerminal OR x:IfcSanitaryTerminal OR x:IfcSpace)
WITH DISTINCT st, doors, x,
     CASE WHEN x:IfcSpace THEN coalesce(x.geo_center, x.placement) ELSE x.placement END AS pos
WHERE pos IS NOT NULL
UNWIND doors AS d
WITH x, d, point.distance(point({x: pos.x, y: pos.y}), point({x: d.placement.x, y: d.placement.y})) AS dist
ORDER BY dist
WITH x, collect({d: d, dist: dist})[0] AS best
WITH x, best.d AS d, best.dist AS dist
CREATE (x)-[:NEAREST_SHAFT_DOOR {derived: true, dist_m: round(dist, 3), dist_cm: round(dist * 100, 1),
                                  basis: 'horizontal distance between placement points, same storey',
                                  door_match_string: $pat}]->(d)
RETURN count(*) AS n
"""

# Which slab lies under which space, across model files (ST slabs vs AR
# spaces is the federation the 9/10 run could not complete). Axis-aligned
# bounding boxes, so overlap is an upper bound for rotated / L-shaped shapes.
SLAB_UNDER_SPACE = """
MATCH (sp:IfcSpace) WHERE sp.geo_status = 'ok'
MATCH (sl:IfcSlab) WHERE sl.geo_status = 'ok'
  AND abs(sl.geo_max_z_m - sp.geo_min_z_m) <= $z_tol_m
WITH sl, sp,
     (CASE WHEN sl.geo_max_x_m < sp.geo_max_x_m THEN sl.geo_max_x_m ELSE sp.geo_max_x_m END -
      CASE WHEN sl.geo_min_x_m > sp.geo_min_x_m THEN sl.geo_min_x_m ELSE sp.geo_min_x_m END) AS ox,
     (CASE WHEN sl.geo_max_y_m < sp.geo_max_y_m THEN sl.geo_max_y_m ELSE sp.geo_max_y_m END -
      CASE WHEN sl.geo_min_y_m > sp.geo_min_y_m THEN sl.geo_min_y_m ELSE sp.geo_min_y_m END) AS oy
WHERE ox > 0 AND oy > 0 AND ox * oy >= $min_overlap_m2
CREATE (sl)-[:UNDER {derived: true, overlap_m2: round(ox * oy, 3),
                     space_area_bbox_m2: round(sp.geo_dx_m * sp.geo_dy_m, 3),
                     dz_m: round(sp.geo_min_z_m - sl.geo_max_z_m, 3),
                     basis: 'axis-aligned bounding-box XY overlap; slab top within z tolerance of space bottom',
                     cross_model: sl.source_tag <> sp.source_tag}]->(sp)
RETURN count(*) AS n
"""


def clear(driver: Driver, database: str) -> None:
    for q in CLEAR:
        run_autocommit(driver, database, q)


def derive(driver: Driver, database: str, shaft_door_pattern: str = DEFAULT_SHAFT_DOOR_PATTERN,
           z_tol_m: float = 0.6, min_overlap_m2: float = 0.05) -> dict[str, int]:
    clear(driver, database)
    s = driver.execute_query(STOREY_OFFSETS, database_=database).summary.counters
    out = {"drv_storey_offsets": s.properties_set // 3}
    r = driver.execute_query(NEAREST_SHAFT_DOOR, pat=shaft_door_pattern, database_=database)
    out["NEAREST_SHAFT_DOOR"] = r.records[0]["n"] if r.records else 0
    r = driver.execute_query(SLAB_UNDER_SPACE, z_tol_m=z_tol_m, min_overlap_m2=min_overlap_m2, database_=database)
    out["UNDER"] = r.records[0]["n"] if r.records else 0
    return out
