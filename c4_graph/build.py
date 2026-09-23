"""
Build the C4 IFC graph: one or more IFC files -> a dedicated Neo4j database.

    python -m c4_graph.build \
        --model AR="path/LXHS-HOCO-ARSTMEP_SHEET.ifc" \
        --model ST-A="path/LXHS-HOCO-ST_A棟_IFC4DTV.ifc" \
        --model ST-B="path/LXHS-HOCO-ST_B棟_IFC4DTV.ifc" \
        --database c4-ifc

Each --model is TAG=PATH; the tag becomes `source_tag` on every node and the
prefix of every `uid`. Reloading a tag replaces only that model. Derived
relations are recomputed over the whole database after loading (skip with
--no-derived).
"""

from __future__ import annotations

import argparse
import sys
import time

from neo4j import GraphDatabase

from ifc_graphrag.config import Config
from c4_graph import derive as derive_mod
from c4_graph.extract import extract
from c4_graph.load import ensure_database, ensure_schema, load


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=[], metavar="TAG=PATH", help="IFC file to load (repeatable)")
    ap.add_argument("--database", default="c4-ifc", help="Neo4j database (created if missing; default %(default)s)")
    ap.add_argument("--no-geometry", action="store_true", help="skip bounding boxes (fast, but geometry questions become unanswerable)")
    ap.add_argument("--no-derived", action="store_true", help="do not write derived relations / drv_* properties")
    ap.add_argument("--derive-only", action="store_true", help="only recompute derived relations")
    ap.add_argument("--shaft-door-pattern", default=derive_mod.DEFAULT_SHAFT_DOOR_PATTERN)
    args = ap.parse_args()

    cfg = Config.from_env()
    driver = GraphDatabase.driver(cfg.neo4j_uri, auth=(cfg.neo4j_user, cfg.neo4j_password))
    try:
        ensure_database(driver, args.database)
        ensure_schema(driver, args.database)
        if not args.derive_only:
            if not args.model:
                ap.error("at least one --model TAG=PATH is required")
            for spec in args.model:
                tag, _, path = spec.partition("=")
                if not path:
                    ap.error(f"--model must be TAG=PATH, got {spec!r}")
                t = time.time()
                rec = extract(path, tag, with_geometry=not args.no_geometry)
                t_ex = time.time() - t
                counts = load(driver, args.database, rec)
                n_nodes = sum(v for k, v in counts.items() if k.startswith("node:"))
                n_rels = sum(v for k, v in counts.items() if k.startswith("rel:"))
                print(f"[{tag}] {path}\n  extracted in {t_ex:.1f}s, loaded {n_nodes} nodes / {n_rels} rels "
                      f"in {time.time() - t - t_ex:.1f}s")
                for k, v in sorted(rec.stats.items()):
                    if k.startswith("duplicate"):
                        print(f"  WARNING {k}: {v}")
        if args.no_derived:
            derive_mod.clear(driver, args.database)
            print("derived relations cleared (--no-derived)")
        else:
            print("derived:", derive_mod.derive(driver, args.database, args.shaft_door_pattern))
    finally:
        driver.close()


if __name__ == "__main__":
    main()
