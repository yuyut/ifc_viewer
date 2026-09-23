// Scheme-layer loader: idempotent load of the four CSVs produced by
// extract_scheme.py into Neo4j.
//
// Before running: copy scheme_layer/output/*.csv into your Neo4j server's
// import directory (the default docker-compose in neo4j/ mounts one — see
// README.md), then run this whole file, e.g.:
//   cat load_scheme.cypher | cypher-shell -u neo4j -p <password>
// or paste it into Neo4j Browser.
//
// Safe to re-run: every write uses MERGE keyed on a stable identifier, so
// re-loading the same (or an updated) extraction will not create duplicates.

// ---------------------------------------------------------------------
// Constraints / indexes (run once; IF NOT EXISTS makes this idempotent)
// ---------------------------------------------------------------------
CREATE CONSTRAINT ifc_element_global_id IF NOT EXISTS
FOR (e:IfcElement) REQUIRE e.globalId IS UNIQUE;

CREATE CONSTRAINT distribution_system_name IF NOT EXISTS
FOR (s:DistributionSystem) REQUIRE s.name IS UNIQUE;

CREATE INDEX property_lookup IF NOT EXISTS
FOR (p:Property) ON (p.elementId, p.psetName, p.propertyName);

// ---------------------------------------------------------------------
// 1. elements.csv -> (:IfcElement)
// ---------------------------------------------------------------------
LOAD CSV WITH HEADERS FROM 'file:///elements.csv' AS row
MERGE (e:IfcElement {globalId: row.global_id})
SET e.ifcClass = row.ifc_class,
    e.name = row.name,
    e.predefinedType = row.predefined_type,
    e.objectType = row.object_type;

// ---------------------------------------------------------------------
// 2. psets.csv -> (:IfcElement)-[:HAS_PROPERTY]->(:Property)
//    Property nodes are scoped to their owning element (elementId is part
//    of the merge key) so identically-named properties on different
//    elements never collide into one node.
// ---------------------------------------------------------------------
LOAD CSV WITH HEADERS FROM 'file:///psets.csv' AS row
MATCH (e:IfcElement {globalId: row.global_id})
MERGE (e)-[:HAS_PROPERTY]->(p:Property {
    elementId: row.global_id,
    psetName: row.pset_name,
    propertyName: row.property_name
})
SET p.value = row.property_value,
    p.provenance = row.provenance;

// ---------------------------------------------------------------------
// 3. topology_edges.csv -> (:IfcElement)-[:CONNECTED_TO]-(:IfcElement)
//    A single directed relationship is stored per unordered pair (the CSV
//    is already de-duplicated by extract_scheme.py). CONNECTED_TO
//    represents a physical connection, not flow direction, so ALWAYS
//    query it without an arrow, e.g. (a)-[:CONNECTED_TO]-(b), to treat it
//    as bidirectional.
// ---------------------------------------------------------------------
LOAD CSV WITH HEADERS FROM 'file:///topology_edges.csv' AS row
MATCH (a:IfcElement {globalId: row.global_id_a})
MATCH (b:IfcElement {globalId: row.global_id_b})
MERGE (a)-[:CONNECTED_TO]->(b);

// ---------------------------------------------------------------------
// 4. system_membership.csv -> (:DistributionSystem), (:IfcElement)-[:MEMBER_OF]->(:DistributionSystem)
// ---------------------------------------------------------------------
LOAD CSV WITH HEADERS FROM 'file:///system_membership.csv' AS row
MERGE (s:DistributionSystem {name: row.system_name})
SET s.predefinedType = row.system_predefined_type
WITH s, row
MATCH (e:IfcElement {globalId: row.global_id})
MERGE (e)-[:MEMBER_OF]->(s);

// ---------------------------------------------------------------------
// Sanity checks
// ---------------------------------------------------------------------
// Node/relationship counts
MATCH (e:IfcElement) RETURN count(e) AS ifcElementCount;
MATCH (p:Property) RETURN count(p) AS propertyCount;
MATCH (s:DistributionSystem) RETURN count(s) AS distributionSystemCount;
MATCH ()-[r:CONNECTED_TO]->() RETURN count(r) AS connectedToCount;
MATCH ()-[r:MEMBER_OF]->() RETURN count(r) AS memberOfCount;

// Elements per ifcClass
MATCH (e:IfcElement)
RETURN e.ifcClass AS ifcClass, count(*) AS n
ORDER BY n DESC;

// System membership breakdown by predefinedType
MATCH (e:IfcElement)-[:MEMBER_OF]->(s:DistributionSystem)
RETURN s.name AS system, s.predefinedType AS predefinedType, count(e) AS memberCount
ORDER BY memberCount DESC;

// Elements with zero CONNECTED_TO edges (topology completeness spot-check —
// mirrors the sh:Warning condition in shapes_tier1.ttl)
MATCH (e:IfcElement)
WHERE NOT (e)-[:CONNECTED_TO]-()
RETURN e.ifcClass AS ifcClass, count(*) AS elementsWithNoTopology
ORDER BY elementsWithNoTopology DESC;

// ---------------------------------------------------------------------
// Validation results import (run after validate.py has produced
// output/validation_report.csv). Loads each finding as a :Violation or
// :DataCompletenessWarning node linked to the source :IfcElement, so the
// audit trail (element -> rule -> finding) stays queryable in Neo4j.
// ---------------------------------------------------------------------
LOAD CSV WITH HEADERS FROM 'file:///validation_report.csv' AS row
MATCH (e:IfcElement {globalId: row.global_id})
CALL {
  WITH e, row
  WITH e, row WHERE row.severity = 'Violation'
  MERGE (e)-[:HAS_FINDING]->(v:Violation {shape: row.shape, message: row.message})
  RETURN v AS finding
  UNION
  WITH e, row
  WITH e, row WHERE row.severity = 'Warning'
  MERGE (e)-[:HAS_FINDING]->(w:DataCompletenessWarning {shape: row.shape, message: row.message})
  RETURN w AS finding
}
RETURN count(finding) AS findingsLoaded;
