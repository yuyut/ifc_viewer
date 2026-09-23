from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _password() -> str:
    """NEO4J_PASSWORD from the environment/.env, else the docker auth file."""
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    auth = ROOT / "neo4j" / "neo4j_auth.txt"
    candidates = [os.getenv("NEO4J_PASSWORD")]
    if auth.exists():
        candidates.append(auth.read_text(encoding="utf-8").strip().split("/", 1)[-1])
    return [c for c in candidates if c]


@pytest.fixture(scope="session")
def driver():
    from neo4j import GraphDatabase
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    for pw in _password():
        d = GraphDatabase.driver(uri, auth=(user, pw), notifications_min_severity="OFF")
        try:
            d.verify_connectivity()
            yield d
            d.close()
            return
        except Exception:
            d.close()
    pytest.skip("Neo4j is not reachable with the configured credentials")


@pytest.fixture(scope="session")
def c4_test_db(driver):
    """Synthetic fixture database, rebuilt for the session and dropped afterwards."""
    from c4_fixture import build_fixture, drop_fixture
    build_fixture(driver)
    yield "c4-test"
    drop_fixture(driver)
