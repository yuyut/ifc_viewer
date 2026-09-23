// C4 IFC graph — reference queries for the evidence-package questions
// (社宅IFC測驗資料包 §「Graph 至少要能回答的問題」). Database: c4-ifc.
// These show that each question is answerable from IFC content alone; they are
// NOT given to the C4 agent (it writes its own Cypher).
// Lengths: *_m / geo_* / placement are metres; raw IFC attributes keep model units (cm).

// Q0  What is loaded (federation inventory, GlobalId collisions across files)
MATCH (m:SourceModel) RETURN m.source_tag, m.file_name, m.schema, m.view_definition, m.length_unit_to_m;
MATCH (n:IfcNode) WHERE n.GlobalId IS NOT NULL
WITH n.GlobalId AS gid, collect(DISTINCT n.source_tag) AS tags WHERE size(tags) > 1
RETURN count(*) AS globalids_shared_across_files;

// Q1  Every wet space: building, storey, size, fixtures (needs AR)
MATCH (st:IfcBuildingStorey)-[:AGGREGATES]->(sp:IfcSpace)
WHERE sp.LongName CONTAINS '衛浴' OR sp.LongName CONTAINS '廁所'
OPTIONAL MATCH (sp)-[:CONTAINS]->(ft) WHERE ft:IfcFlowTerminal OR ft:IfcSanitaryTerminal
RETURN sp.source_tag, st.Name AS storey, sp.Name, sp.LongName,
       round(sp.geo_dx_m, 2) AS dx_m, round(sp.geo_dy_m, 2) AS dy_m,
       collect(ft.ObjectType) AS fixtures
ORDER BY storey, sp.Name;

// Q2  Toilet -> nearest shaft access door on the same storey; storeys with no such door
MATCH (t)-[r:NEAREST_SHAFT_DOOR]->(d:IfcDoor) WHERE t.ObjectType CONTAINS 'Toilet'
RETURN t.source_tag, t.GlobalId, t.ObjectType, r.dist_m, d.GlobalId ORDER BY r.dist_m DESC;
MATCH (st:IfcBuildingStorey)
WHERE NOT EXISTS { (st)-[:CONTAINS]->(d:IfcDoor) WHERE d.ObjectType CONTAINS '管道間' }
RETURN st.source_tag, st.Name ORDER BY st.source_tag, st.Elevation;

// Q3  Slab thickness, top-face offset from its storey, XY extent, spaces above
MATCH (st:IfcBuildingStorey)-[:CONTAINS]->(s:IfcSlab)
OPTIONAL MATCH (s)-[u:UNDER]->(sp:IfcSpace)
RETURN s.source_tag AS src, st.Name AS storey, st.Elevation AS elev, s.ObjectType, s.geo_status,
       round(s.geo_dz_m * 100, 1) AS bbox_thickness_cm, s.drv_top_offset_from_storey_cm,
       [s.geo_min_x_m, s.geo_min_y_m, s.geo_max_x_m, s.geo_max_y_m] AS xy_bbox_m,
       collect({space: sp.LongName, overlap_m2: u.overlap_m2}) AS spaces_above
ORDER BY src, elev;

// Q4  Slabs with openings, and which wet space is above each opening
MATCH (o:IfcOpeningElement)-[:VOIDS]->(s:IfcSlab)
OPTIONAL MATCH (s)-[:UNDER]->(sp:IfcSpace)
WHERE o.geo_min_x_m < sp.geo_max_x_m AND o.geo_max_x_m > sp.geo_min_x_m
  AND o.geo_min_y_m < sp.geo_max_y_m AND o.geo_max_y_m > sp.geo_min_y_m
RETURN s.source_tag, s.GlobalId, o.GlobalId, collect(sp.LongName) AS spaces_above;

// Q5  Any element's property sets / values (TW_ prefix? PredefinedType? Qto Height?)
MATCH (p:Pset) WHERE p.Name STARTS WITH 'TW_' OR p.Name STARTS WITH 'PSet_TW' RETURN count(p) AS tw_psets;
MATCH (f:IfcFlowTerminal) RETURN f.PredefinedType, count(*);
MATCH (sp:IfcSpace)-[:HAS_PSET]->(:Pset {Name: 'Qto_SpaceBaseQuantities'})-[:HAS_PROP]->(pr:Property {Name: 'Height'})
RETURN sp.source_tag, pr.NominalValue AS height, count(*) ORDER BY height;

// Q6  Door sizes (which bathrooms have 0.75 x 2.10 doors)
MATCH (d:IfcDoor) RETURN d.source_tag, d.OverallWidth, d.OverallHeight, count(*) ORDER BY count(*) DESC;

// Q7  Geo-reference and duplicated spatial containers
MATCH (s:IfcSite) RETURN s.source_tag, s.GlobalId, s.Name, s.ref_latitude_deg, s.ref_longitude_deg;
MATCH (n) WHERE n:IfcProject OR n:IfcSite OR n:IfcBuilding OR n:IfcBuildingStorey
RETURN n.source_tag, n.ifc_class, n.Name, count(*) AS c ORDER BY c DESC;

// Q8  Structural sections and slab types per storey; AR vs ST slab-type mismatch
MATCH (st:IfcBuildingStorey)-[:CONTAINS]->(b:IfcBeam)
RETURN b.source_tag, st.Name, b.ObjectType, count(*) ORDER BY b.source_tag, st.Name;
MATCH (s:IfcSlab) RETURN s.source_tag, s.ObjectType, round(s.geo_dz_m * 100) AS cm, count(*) ORDER BY s.source_tag;

// Q9  Port connectivity between traps / toilets / basins (expected 0 — provably)
MATCH (p:IfcDistributionPort) RETURN count(p) AS ports;
MATCH ()-[r:CONNECTS_PORT|PORT_OF]->() RETURN type(r), count(r);
