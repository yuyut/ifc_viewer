import json
import time

from ifc_graphrag.query.schema_retriever import SchemaRetriever, schema_cache_path


def test_cache_file_is_per_database():
    assert schema_cache_path("c4-ifc") != schema_cache_path("neo4j")
    assert schema_cache_path("c4-ifc").name == ".schema_cache.c4-ifc.json"


def test_cache_from_another_database_is_ignored(tmp_path):
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"cached_at": time.time(), "database": "neo4j",
                                 "labels": ["Wall"], "sem_fields": {"Wall": ["sem_material"]}}), encoding="utf-8")
    c4 = SchemaRetriever(driver=None, database="c4-ifc", auto_load=False, cache_path=cache)
    assert c4._load_cache() is False
    general = SchemaRetriever(driver=None, database="neo4j", auto_load=False, cache_path=cache)
    assert general._load_cache() is True and general.labels == ["Wall"]


def test_legacy_cache_without_database_key_is_ignored(tmp_path):
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"cached_at": time.time(), "labels": ["Wall"]}), encoding="utf-8")
    assert SchemaRetriever(driver=None, database="neo4j", auto_load=False, cache_path=cache)._load_cache() is False
