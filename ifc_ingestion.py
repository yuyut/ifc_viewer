import os
import sys
import argparse
from pathlib import Path

from neo4j.exceptions import AuthError, ServiceUnavailable

from ifc_parser import IFCParser
from graph_builder import IFCGraphBuilder
from neo4j_loader import Neo4jLoader, load_env_file
from schema_retriever import SchemaRetriever

DEFAULT_NEO4J_URI = "bolt://localhost:7687"
DEFAULT_NEO4J_USER = "neo4j"
DEFAULT_NEO4J_DATABASE = "neo4j"
REPO_ROOT = Path(__file__).resolve().parent
ENV_FILE = REPO_ROOT / ".env"


def run_ingestion(
    ifc_path: str,
    uri: str,
    username: str,
    password: str,
    database: str,
    clear: bool = True,
    print_schema: bool = False,
) -> None:
    print(f"Parsing {ifc_path}...")
    parser = IFCParser(ifc_path)
    parsed_data = parser.parse_all()

    print(
        f"  Storeys:       {len(parsed_data['storeys'])}\n"
        f"  Elements:      {len(parsed_data['elements'])}\n"
        f"  Materials:     {len(parsed_data['materials'])}\n"
        f"  Relationships: {len(parsed_data['relationships'])}"
    )

    print("Building graph...")
    builder = IFCGraphBuilder(parsed_data)
    graph_data = builder.build()

    print(
        f"  Nodes:         {len(graph_data['nodes'])}\n"
        f"  Relationships: {len(graph_data['relationships'])}"
    )

    loader = Neo4jLoader(uri=uri, username=username, password=password, database=database)

    try:
        print(f"Connecting to Neo4j at {uri}...")
        loader.verify_connection()

        if clear:
            print("Clearing existing data...")
            loader.clear_database()

        print("Creating constraints and indexes...")
        loader.create_constraints()
        loader.create_indexes()

        print("Loading graph...")
        loader.load_graph(graph_data)

        if print_schema:
            print("\nSchema:")
            retriever = SchemaRetriever(loader.driver, database=database)
            print(retriever.get_context()["schema"])

        print("\nDone.")

    finally:
        loader.close()


def main():
    load_env_file(ENV_FILE)

    parser = argparse.ArgumentParser(
        description="Parse an IFC file and load it into Neo4j."
    )
    parser.add_argument("ifc_file", help="Path to the .ifc file")
    parser.add_argument("--uri", default=os.getenv("NEO4J_URI", DEFAULT_NEO4J_URI))
    parser.add_argument("--user", default=os.getenv("NEO4J_USER", DEFAULT_NEO4J_USER))
    parser.add_argument("--password", default=os.getenv("NEO4J_PASSWORD"))
    parser.add_argument("--database", default=os.getenv("NEO4J_DATABASE", DEFAULT_NEO4J_DATABASE))
    parser.add_argument(
        "--no-clear",
        action="store_true",
        help="Skip clearing the database before loading",
    )
    parser.add_argument(
        "--schema",
        action="store_true",
        help="Print the Neo4j schema after loading",
    )

    args = parser.parse_args()

    if not args.password:
        print(
            "NEO4J_PASSWORD is not set.\n"
            f"Add it to {ENV_FILE}, for example:\n"
            "  NEO4J_PASSWORD=your_password",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        run_ingestion(
            ifc_path=args.ifc_file,
            uri=args.uri,
            username=args.user,
            password=args.password,
            database=args.database,
            clear=not args.no_clear,
            print_schema=args.schema,
        )
    except FileNotFoundError as e:
        print(f"IFC file not found: {e}", file=sys.stderr)
        sys.exit(1)
    except ServiceUnavailable:
        print(
            f"Could not connect to Neo4j at {args.uri}.\n"
            "Make sure Neo4j is running and Bolt is listening on port 7687.\n"
            "For a local Docker instance:\n"
            "  docker run --name ifc-neo4j -p 7474:7474 -p 7687:7687 "
            "-e NEO4J_AUTH=neo4j/your_password neo4j:latest",
            file=sys.stderr,
        )
        sys.exit(1)
    except AuthError:
        print(
            f"Neo4j rejected the credentials for user '{args.user}'.\n"
            "Check NEO4J_USER and NEO4J_PASSWORD.",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
