import os
import sys
import re
from pathlib import Path
from typing import Dict, List, Any

from neo4j import GraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable
from tqdm import tqdm

from ifc_graphrag.constants import GRAPH_LABELS, HOUSEKEEPING_LABELS, RELATIONSHIP_TYPES

_ARCHIVE_LABEL = next(iter(HOUSEKEEPING_LABELS))

_VALID_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def validate_cypher_name(name: str, allowed: set[str], kind: str) -> str:
    """
    Neo4j labels and relationship types cannot be parameterized,
    so they must be validated before string interpolation.
    """
    if not name:
        raise ValueError(f"Empty {kind} is not allowed.")

    if not _VALID_NAME_RE.match(name):
        raise ValueError(f"Invalid {kind}: {name}")

    if name not in allowed:
        raise ValueError(f"Unsupported {kind}: {name}")

    return name


def clean_properties(properties: Dict[str, Any]) -> Dict[str, Any]:
    """Strips None and nested dicts — Neo4j only accepts primitive values and flat lists."""
    cleaned: Dict[str, Any] = {}

    for key, value in properties.items():
        if value is None:
            continue

        if isinstance(value, (str, int, float, bool)):
            cleaned[key] = value

        elif isinstance(value, list):
            cleaned[key] = [
                item for item in value
                if isinstance(item, (str, int, float, bool))
            ]

        else:
            cleaned[key] = str(value)

    return cleaned


class Neo4jLoader:
    def __init__(self, uri: str, username: str, password: str, database: str = "neo4j"):
        self.driver = GraphDatabase.driver(uri, auth=(username, password))
        self.database = database

    def close(self):
        self.driver.close()

    def verify_connection(self):
        self.driver.verify_connectivity()

    def ensure_database(self):
        """Create the target database if it does not already exist."""
        import time

        with self.driver.session(database="system") as session:
            session.run(
                f"CREATE DATABASE `{self.database}` IF NOT EXISTS"
            )

        # Database creation is async — wait until it's reachable.
        for _ in range(30):
            try:
                with self.driver.session(database=self.database) as session:
                    session.run("RETURN 1")
                return
            except Exception:
                time.sleep(1)

        raise RuntimeError(
            f"Database '{self.database}' was created but did not become "
            "available within 30 seconds."
        )
    
    def clear_database(self, batch_size: int = 10_000):
        """Delete all nodes and relationships in batches to avoid out-of-memory."""
        while True:
            with self.driver.session(database=self.database) as session:
                result = session.run(
                    "MATCH (n) WITH n LIMIT $limit DETACH DELETE n "
                    "RETURN count(*) AS deleted",
                    limit=batch_size,
                )
                deleted = result.single()["deleted"]
                if deleted == 0:
                    break

    def create_constraints(self):
        # global_id alone is no longer unique on its own: the same IFC
        # GlobalId legitimately recurs across model versions of the same
        # element, so any pre-existing single-property constraint on it
        # must be dropped before the composite (project/version-scoped)
        # constraint can be created.
        drop_queries = [
            "DROP CONSTRAINT element_global_id_unique IF EXISTS",
            "DROP CONSTRAINT storey_global_id_unique IF EXISTS",
        ]

        queries = [
            "CREATE CONSTRAINT graphnode_id_unique IF NOT EXISTS FOR (n:GraphNode) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT material_id_unique IF NOT EXISTS FOR (m:Material) REQUIRE m.id IS UNIQUE",
            "CREATE CONSTRAINT property_id_unique IF NOT EXISTS FOR (p:Property) REQUIRE p.id IS UNIQUE",
            "CREATE CONSTRAINT quantity_id_unique IF NOT EXISTS FOR (q:Quantity) REQUIRE q.id IS UNIQUE",
            "CREATE CONSTRAINT element_version_identity_unique IF NOT EXISTS "
            "FOR (e:Element) REQUIRE (e.project_id, e.model_version, e.global_id) IS UNIQUE",
            "CREATE CONSTRAINT storey_version_identity_unique IF NOT EXISTS "
            "FOR (s:Storey) REQUIRE (s.project_id, s.model_version, s.global_id) IS UNIQUE",
        ]

        with self.driver.session(database=self.database) as session:
            for query in drop_queries:
                session.run(query)
            for query in queries:
                session.run(query)

    def create_indexes(self):
        queries = [
            "CREATE INDEX element_category_index IF NOT EXISTS FOR (e:Element) ON (e.category)",
            "CREATE INDEX element_storey_name_index IF NOT EXISTS FOR (e:Element) ON (e.storey_name)",
            "CREATE INDEX property_full_name_index IF NOT EXISTS FOR (p:Property) ON (p.full_name)",
            "CREATE INDEX property_name_index IF NOT EXISTS FOR (p:Property) ON (p.name)",
            "CREATE INDEX quantity_full_name_index IF NOT EXISTS FOR (q:Quantity) ON (q.full_name)",
            "CREATE INDEX quantity_name_index IF NOT EXISTS FOR (q:Quantity) ON (q.name)",
            "CREATE INDEX material_name_index IF NOT EXISTS FOR (m:Material) ON (m.name)",
            "CREATE INDEX graphnode_project_id_index IF NOT EXISTS FOR (n:GraphNode) ON (n.project_id)",
            "CREATE INDEX graphnode_model_version_index IF NOT EXISTS FOR (n:GraphNode) ON (n.model_version)",
            "CREATE INDEX graphnode_is_current_index IF NOT EXISTS FOR (n:GraphNode) ON (n.is_current)",
        ]

        with self.driver.session(database=self.database) as session:
            for query in queries:
                session.run(query)

    def load_graph(self, graph_data: Dict[str, List[Dict[str, Any]]]) -> Dict[str, int]:
        nodes = graph_data.get("nodes", [])
        relationships = graph_data.get("relationships", [])

        with self.driver.session(database=self.database) as session:
            for node in tqdm(nodes, desc="Loading nodes", unit="node"):
                session.execute_write(self._create_node, node)

            for rel in tqdm(relationships, desc="Loading relationships", unit="rel"):
                session.execute_write(self._create_relationship, rel)

        return {"nodes_loaded": len(nodes), "relationships_loaded": len(relationships)}

    def archive_stale_versions(self, project_id: str, model_version: str) -> int:
        """
        Strips queryable labels (Element/Storey and their specific subtype)
        from any existing nodes belonging to the same project but a
        different model_version, replacing them with the housekeeping
        :Archived label. This makes ordinary label-based MATCH queries
        (:Wall, :Storey, ...) never see stale-version data, without needing
        the query generator to know about versioning at all.

        Nodes for the version just loaded, and nodes belonging to other
        projects, are left untouched. Returns the number of nodes archived.
        """
        with self.driver.session(database=self.database) as session:
            rows = session.run(
                "MATCH (n:GraphNode {project_id: $project_id}) "
                "WHERE n.model_version IS NOT NULL AND n.model_version <> $model_version "
                "AND NOT n:" + _ARCHIVE_LABEL + " "
                "RETURN n.id AS id, labels(n) AS labels",
                project_id=project_id,
                model_version=model_version,
            ).data()

            archived = 0
            for row in rows:
                labels_to_remove = [
                    validate_cypher_name(label, GRAPH_LABELS, "label")
                    for label in row["labels"]
                    if label != "GraphNode" and label in GRAPH_LABELS
                ]
                if not labels_to_remove:
                    continue

                remove_expr = ":".join(labels_to_remove)
                session.run(
                    f"MATCH (n:GraphNode {{id: $id}}) "
                    f"SET n:{_ARCHIVE_LABEL}, n.is_current = false "
                    f"REMOVE n:{remove_expr}",
                    id=row["id"],
                )
                archived += 1

            return archived

    @staticmethod
    def _create_node(tx, node: Dict[str, Any]):
        node_id = node["id"]
        main_label = validate_cypher_name(node["label"], GRAPH_LABELS, "label")

        extra_labels = node.get("extra_labels", [])
        validated_extra_labels = [
            validate_cypher_name(label, GRAPH_LABELS, "label")
            for label in extra_labels
        ]

        labels = list(dict.fromkeys(["GraphNode"] + validated_extra_labels + [main_label]))
        label_expr = ":".join(labels)

        properties = clean_properties(node.get("properties", {}))

        tx.run(
            f"MERGE (n:{label_expr} {{id: $id}}) SET n += $properties",
            id=node_id,
            properties=properties,
        )

    @staticmethod
    def _create_relationship(tx, rel: Dict[str, Any]):
        start_id = rel["start_id"]
        end_id = rel["end_id"]
        rel_type = validate_cypher_name(rel["type"], RELATIONSHIP_TYPES, "relationship type")
        properties = clean_properties(rel.get("properties", {}))

        tx.run(
            f"MATCH (a:GraphNode {{id: $start_id}}) "
            f"MATCH (b:GraphNode {{id: $end_id}}) "
            f"MERGE (a)-[r:{rel_type}]->(b) "
            f"SET r += $properties",
            start_id=start_id,
            end_id=end_id,
            properties=properties,
        )


if __name__ == "__main__":
    from ifc_graphrag.config import Config
    from ifc_graphrag.ingestion.parser import IFCParser
    from ifc_graphrag.ingestion.builder import IFCGraphBuilder

    cfg = Config.from_env()

    if not cfg.neo4j_password:
        print("NEO4J_PASSWORD is not set in .env", file=sys.stderr)
        sys.exit(1)

    loader = Neo4jLoader(
        uri=cfg.neo4j_uri,
        username=cfg.neo4j_user,
        password=cfg.neo4j_password,
        database=cfg.neo4j_database,
    )

    try:
        loader.verify_connection()
    except ServiceUnavailable:
        loader.close()
        print(f"Could not connect to Neo4j at {cfg.neo4j_uri}.", file=sys.stderr)
        sys.exit(1)
    except AuthError:
        loader.close()
        print(f"Neo4j rejected the credentials for user '{cfg.neo4j_user}'.", file=sys.stderr)
        sys.exit(1)

    parser = IFCParser("data\\FG_Y26_AR.ifc")
    parsed_data = parser.parse_all()

    graph_builder = IFCGraphBuilder(parsed_data)
    graph_data = graph_builder.build()

    try:
        loader.clear_database()
        loader.create_constraints()
        loader.create_indexes()
        loader.load_graph(graph_data)

        from ifc_graphrag.query.schema_retriever import schema_cache_path

        cache_path = schema_cache_path(cfg.neo4j_database)
        if cache_path.exists():
            cache_path.unlink()
            print("Schema cache cleared.")

    finally:
        loader.close()
