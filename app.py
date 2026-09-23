from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable

from ifc_graphrag.config import Config

load_dotenv()

st.set_page_config(
    page_title="IFC GraphRAG",
    page_icon="🏗️",
    layout="wide",
)


def _cfg(key: str, default: str = "") -> str:
    """Read from Streamlit secrets first, then .env / environment."""
    try:
        return st.secrets.get(key, os.getenv(key, default))
    except Exception:
        return os.getenv(key, default)


def _get(key, default=None):
    return st.session_state.get(key, default)


def _set(key, value):
    st.session_state[key] = value


# ── IFC viewer helpers ────────────────────────────────────────────────────────

_SAMPLE_IFC = Path("data/ifc_sample.ifc")


@st.cache_data
def _load_geometry_json(path: str) -> str | None:
    """Extract element geometry from IFC server-side via ifcopenshell.geom → JSON for Three.js."""
    try:
        import ifcopenshell
        import ifcopenshell.geom

        model    = ifcopenshell.open(path)
        settings = ifcopenshell.geom.settings()
        settings.set(settings.USE_WORLD_COORDS, True)

        elements = []
        for product in model.by_type("IfcProduct"):
            guid = getattr(product, "GlobalId", None)
            if not guid:
                continue
            try:
                shape = ifcopenshell.geom.create_shape(settings, product)
                geo   = shape.geometry
                if not geo.verts:
                    continue
                entry: dict = {
                    "guid":  guid,
                    "verts": [round(v, 4) for v in geo.verts],
                    "faces": list(geo.faces),
                }
                try:
                    if geo.materials:
                        m = geo.materials[0]
                        entry["color"] = [round(m.diffuse.r, 3), round(m.diffuse.g, 3), round(m.diffuse.b, 3)]
                except Exception:
                    pass
                elements.append(entry)
            except Exception:
                pass

        return json.dumps(elements)
    except Exception:
        return None


def _extract_global_ids(records: list[dict]) -> list[str]:
    """Pull IFC GlobalId strings out of Neo4j result records regardless of key naming."""
    ids: set[str] = set()
    for record in records:
        for key, val in record.items():
            k = key.lower().replace(".", "").replace("_", "").replace(" ", "")
            if "globalid" in k and isinstance(val, str) and val:
                ids.add(val)
            elif not isinstance(val, (str, int, float, bool, type(None))):
                try:
                    gid = val.get("global_id") if hasattr(val, "get") else None
                    if isinstance(gid, str) and gid:
                        ids.add(gid)
                except Exception:
                    pass
    return sorted(ids)


_VIEWER_HTML = Path("viewer.html").read_text(encoding="utf-8")


def _ifc_viewer_html(geometry_json: str, global_ids: list[str]) -> str:
    return (
        _VIEWER_HTML
        .replace("__GLOBAL_IDS__",    json.dumps(global_ids))
        .replace("__GEOMETRY_JSON__", geometry_json)
    )


if _get("driver") is None and _get("connection_error") is None:
    # _cfg already checks st.secrets then .env/env with the same (key, default)
    # signature as os.getenv, so it can drive Config.from_env()'s resolver
    # directly — this is what keeps GROQ_MODEL/GROQ_API_KEY (not a hardcoded
    # stale default) as the actual model Streamlit uses.
    cfg = Config.from_env(getenv=_cfg)

    if not cfg.neo4j_password:
        _set("connection_error", "NEO4J_PASSWORD is not set in .env or Streamlit secrets.")
    else:
        try:
            driver = GraphDatabase.driver(cfg.neo4j_uri, auth=(cfg.neo4j_user, cfg.neo4j_password))
            driver.verify_connectivity()
            _set("driver", driver)
            _set("cfg", cfg)
        except ServiceUnavailable:
            _set("connection_error", f"Cannot reach Neo4j at {cfg.neo4j_uri}.")
        except AuthError:
            _set("connection_error", f"Authentication failed for user '{cfg.neo4j_user}'.")
        except Exception as exc:
            _set("connection_error", str(exc))


with st.sidebar:
    st.title("IFC GraphRAG")
    st.divider()

    err = _get("connection_error")
    driver = _get("driver")
    cfg: Config = _get("cfg")

    if err:
        st.error(f"**Neo4j** — {err}")
    elif driver:
        st.success("**Neo4j** connected")
        st.caption(cfg.neo4j_uri if cfg else "")

    st.divider()
    st.caption("Connection and LLM settings are read from `.env` / Streamlit secrets.")


tab_ingest, tab_query = st.tabs(["Ingest IFC", "Query"])


with tab_ingest:
    st.header("Ingest an IFC file")
    st.caption(
        "Parses the IFC file, runs semantic enrichment, "
        "builds the graph, and loads it into Neo4j."
    )

    ingest_db = st.text_input(
        "Target database",
        value = cfg.neo4j_database if cfg else "neo4j",
        placeholder = "neo4j",
        help = "Neo4j database to write into. Leave as-is to use the default.",
    ).strip() or (cfg.neo4j_database if cfg else "neo4j")

    if driver and cfg:
        try:
            with driver.session(database=ingest_db) as _s:
                _counts = _s.run(
                    "MATCH (e:Element) "
                    "RETURN e.category AS category, count(*) AS n "
                    "ORDER BY n DESC"
                ).data()
            _total = sum(r["n"] for r in _counts)
            if _total > 0:
                _label_summary = ", ".join(f"{r['category']} ({r['n']})" for r in _counts[:6])
                st.success(
                    f"**Database already contains {_total} elements** — "
                    f"{_label_summary}. "
                    "You can skip ingestion and go straight to the **Query** tab."
                )
            else:
                st.warning("The database is empty — upload an IFC file to get started.")
        except Exception:
            pass

    st.info(
        "⏳ Large models (500+ elements) can take **2–5 minutes** to ingest. "
        "The step-by-step status below will update as each stage completes."
    )

    uploaded_file = st.file_uploader("Choose an IFC file", type=["ifc"])

    from ifc_graphrag.ingestion.provenance import parse_filename

    project_id = model_version = discipline = ""
    if uploaded_file is not None:
        guess = parse_filename(uploaded_file.name)
        if not guess.matched:
            st.caption(
                f"Filename doesn't match the PROJECT_VERSION_DISCIPLINE.ifc convention — "
                f"fill these in manually."
            )
        col_p, col_v, col_d = st.columns(3)
        with col_p:
            project_id = st.text_input("Project ID", value=guess.project_id)
        with col_v:
            model_version = st.text_input("Model version", value=guess.model_version)
        with col_d:
            discipline = st.text_input("Discipline", value=guess.discipline)

    clear_db = st.checkbox(
        "Clear ALL data (all projects) before loading",
        value=False,
        help=(
            "Leave unchecked to keep other projects/versions. A new model version "
            "for the same Project ID automatically archives the previous version "
            "instead of overwriting it."
        ),
    )

    missing_provenance = uploaded_file is not None and (not project_id or not model_version)

    ingest_btn = st.button(
        "Ingest",
        disabled=(uploaded_file is None or driver is None or missing_provenance),
        use_container_width=True,
        type="primary",
    )

    if driver is None and not _get("connection_error"):
        st.warning("Neo4j is not connected (see sidebar).")
    elif _get("connection_error"):
        st.error(_get("connection_error"))
    elif uploaded_file is None:
        st.info("Upload an IFC file to enable ingestion.")
    elif missing_provenance:
        st.warning("Project ID and Model version are required before ingesting.")

    if ingest_btn and uploaded_file and driver and cfg:
        with st.status("Running ingestion pipeline…", expanded=True) as status:
            try:
                with tempfile.NamedTemporaryFile(suffix=".ifc", delete=False) as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    tmp_path = tmp.name

                st.write("**Step 1 / 5** — Parsing IFC…")
                from ifc_graphrag.ingestion.parser import IFCParser
                parser = IFCParser(tmp_path)
                parsed_data = parser.parse_all()
                el_count = len(parsed_data.get("elements", []))
                st.write(f"  {el_count} elements, {len(parsed_data.get('storeys', []))} storeys.")

                st.write("**Step 2 / 5** — Building graph (+ semantic enrichment)…")
                from ifc_graphrag.ingestion.builder import IFCGraphBuilder
                graph_builder = IFCGraphBuilder(
                    parsed_data,
                    project_id=project_id,
                    model_version=model_version,
                    discipline=discipline,
                    source_file=uploaded_file.name,
                )
                graph_data = graph_builder.build()
                st.write(f"  {len(graph_data['nodes'])} nodes, {len(graph_data['relationships'])} relationships.")

                st.write("**Step 3 / 5** — Ensuring database `{ingest_db}` exists…")
                from ifc_graphrag.ingestion.loader import Neo4jLoader
                loader = Neo4jLoader(
                    uri=cfg.neo4j_uri,
                    username=cfg.neo4j_user,
                    password=cfg.neo4j_password,
                    database=ingest_db,
                )
                loader.ensure_database()

                st.write("**Step 3 / 5** — Loading into Neo4j…")
                if clear_db:
                    loader.clear_database()
                loader.create_constraints()
                loader.create_indexes()
                loader.load_graph(graph_data)

                archived_count = 0
                if not clear_db:
                    archived_count = loader.archive_stale_versions(project_id, model_version)

                loader.close()

                st.write("**Step 5 / 5** — Clearing schema cache…")
                from ifc_graphrag.query.schema_retriever import schema_cache_path
                schema_cache_path(ingest_db).unlink(missing_ok=True)
                _set("engine", None)

                Path(tmp_path).unlink(missing_ok=True)
                status.update(label="Ingestion complete!", state="complete")
                st.success(
                    f"Loaded **{el_count}** elements into Neo4j as **{project_id}/{model_version}**. "
                    + (f"Archived {archived_count} node(s) from the previous version. " if archived_count else "")
                    + "Switch to the **Query** tab to explore."
                )

                report = graph_data.get("report")
                if report is not None:
                    with st.expander("Ingestion report", expanded=False):
                        st.json(report.to_dict())

            except Exception as exc:
                status.update(label="Ingestion failed", state="error")
                st.error(str(exc))
                try:
                    Path(tmp_path).unlink(missing_ok=True)
                except Exception:
                    pass


def _c4_agent_ui(driver, cfg):
    """C4 IFC graph: multi-step agent over the strict IFC-only graph (c4_graph/)."""
    from ifc_graphrag.query.agent import MAX_TOOL_CALLS, IFCAgent
    from ifc_graphrag.query.profile import C4, C4_TEST

    profile = C4
    if st.checkbox("Use the synthetic test fixture (c4-test) instead — not study evidence", value=False):
        profile = C4_TEST
    st.caption(f"Database: `{profile.locked_database}` · IFC content only · at most {MAX_TOOL_CALLS} tool calls")

    question = st.text_input(
        "Ask a question about the IFC models",
        placeholder="e.g. Which bathrooms overlap lowered structural slabs?",
        key="c4_question",
    )
    if not st.button("Run agent", disabled=not question, type="primary", key="c4_run"):
        return

    try:
        agent = IFCAgent(driver, profile=profile, llm_model=cfg.llm_model,
                         llm_base_url=cfg.llm_base_url, llm_api_key=cfg.llm_api_key)
        with st.spinner("Querying the IFC graph…"):
            result = agent.run(question)
    except Exception as exc:
        st.error(str(exc))
        return

    st.markdown(f"### {result.answer}")
    emoji = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(result.confidence, "")
    st.caption(f"{emoji} {result.confidence} confidence · {result.tool_call_count} tool call(s) · "
               f"status {result.status}" + (f" · source models: {', '.join(result.source_models)}"
                                            if result.source_models else ""))
    if not result.research_evidence:
        st.warning("Synthetic fixture database — these results are not study evidence.")
    for w in result.warnings:
        st.caption(f"⚠️ {w}")
    for m in result.missing_information:
        st.caption(f"ℹ️ {m}")

    if result.evidence:
        with st.expander(f"Evidence ({len(result.evidence)} entities)", expanded=False):
            st.dataframe([{"step": e.step, "entity_key": e.entity_key, "ifc_class": e.ifc_class,
                           "name": e.name, "source": e.source_filename or e.source_tag,
                           "derived": e.derived, **e.relevant_values} for e in result.evidence],
                         use_container_width=True)
    with st.expander(f"Tool trace ({result.tool_call_count} call(s), "
                     f"{result.token_usage.get('prompt_tokens', 0)} prompt tokens)", expanded=False):
        st.dataframe(result.trace(), use_container_width=True)
        for s in result.tool_steps:
            if s.cypher:
                st.caption(f"Step {s.step} — {s.tool}")
                st.code(s.cypher, language="cypher")
    with st.expander("Raw records", expanded=False):
        for s in result.tool_steps:
            st.caption(f"Step {s.step}: {s.summary}")
            st.json(s.records[:50], expanded=False)

    _set("viewer_gids", [e.global_id for e in result.evidence if e.global_id])


with tab_query:
    st.header("Natural language query")

    query_mode = st.radio(
        "Graph", ["General graph", "C4 IFC graph (agent)"], horizontal=True, key="query_mode",
        help="C4 queries the strict IFC-only graph built by c4_graph/ with a multi-step agent.",
    )

    if driver is None:
        st.warning("Neo4j is not connected (see sidebar).")
    elif query_mode.startswith("C4"):
        _c4_agent_ui(driver, cfg)
    else:
        query_db = st.text_input(
            "Target database",
            value=cfg.neo4j_database if cfg else "neo4j",
            placeholder="neo4j",
            help="Neo4j database to query. Change this to query a different project.",
            key="query_db_input",
        ).strip() or (cfg.neo4j_database if cfg else "neo4j")

        # Recreate engine when the target database changes
        if _get("engine") is None or _get("engine_db") != query_db:
            try:
                from ifc_graphrag.query.engine import QueryEngine
                engine = QueryEngine(
                    driver=driver,
                    database=query_db,
                    llm_model=cfg.llm_model,
                    llm_base_url=cfg.llm_base_url,
                    llm_api_key=cfg.llm_api_key,
                )
                _set("engine_db", query_db)
            except Exception as exc:
                st.error(f"Failed to initialise query engine: {exc}")
                engine = None
        else:
            engine = _get("engine")

        question = st.text_input(
            "Ask a question about the building",
            placeholder="e.g. Which walls use concrete? / 哪些牆使用混凝土?",
        )

        run_btn = st.button(
            "Run query",
            disabled=(not question or engine is None),
            type="primary",
        )

        if run_btn and question and engine:
            with st.spinner("Running…"):
                try:
                    result = engine.run(question)
                except Exception as exc:
                    st.error(str(exc))
                    result = None

            if result:
                col1, col2 = st.columns([3, 1])
                with col1:
                    args_str = f"  args={result.tool_arguments}" if result.tool_arguments else ""
                    st.caption(f"Tool: **{result.tool_used}**{args_str}")
                with col2:
                    if result.needs_vector_search:
                        st.warning("Needs vector search")

                if result.answer:
                    confidence_emoji = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(
                        result.answer.confidence, ""
                    )
                    st.markdown(f"### {result.answer.answer}")
                    st.caption(f"Confidence: {confidence_emoji} {result.answer.confidence}")

                    if result.answer.sources:
                        source_bits = [
                            f"{s.file} ({s.revision})" if s.revision else s.file
                            for s in result.answer.sources
                        ]
                        st.caption("Sources: " + ", ".join(source_bits))

                    if result.answer.missing_information:
                        for info in result.answer.missing_information:
                            st.caption(f"⚠️ {info}")

                if result.cypher:
                    with st.expander("Generated Cypher", expanded=False):
                        st.code(result.cypher, language="cypher")

                for w in result.validation.warnings:
                    st.warning(w)

                if result.error:
                    st.error(result.error)
                elif result.message:
                    st.info(result.message)

                if result.records:
                    st.success(f"{len(result.records)} row(s) returned.")
                    st.dataframe(result.records, use_container_width=True)
                elif not result.error:
                    st.info("Query ran successfully but returned no rows.")

                # Store GlobalIds for 3D viewer
                _set("viewer_gids", _extract_global_ids(result.records))

                history = _get("history", [])
                history.insert(0, {
                    "question": question,
                    "tool": result.tool_used,
                    "rows": len(result.records),
                    "error": result.error or "",
                })
                _set("history", history[:20])

        history = _get("history", [])
        if history:
            st.divider()
            with st.expander(f"Query history ({len(history)} recent)", expanded=False):
                st.dataframe(history, use_container_width=True)

        # ── 3D Viewer ─────────────────────────────────────────────────────────
        st.divider()
        show_viewer = st.checkbox(
            "Show 3D Viewer (ifc_sample.ifc)",
            value=_get("show_viewer", False),
            key="show_viewer_cb",
        )
        _set("show_viewer", show_viewer)

        if show_viewer:
            with st.spinner("Extracting geometry…"):
                geom_json = _load_geometry_json(str(_SAMPLE_IFC))
            if geom_json is None:
                st.error(f"Geometry extraction failed — check that {_SAMPLE_IFC} exists and ifcopenshell.geom is available.")
            else:
                gids = _get("viewer_gids", [])
                if gids:
                    st.caption(f"Highlighting **{len(gids)}** element(s) from last query.")
                else:
                    st.caption(
                        "Full model — no element `global_id`s in last result. "
                        "Run a query that returns individual elements to highlight them."
                    )
                components.html(_ifc_viewer_html(geom_json, gids), height=570, scrolling=False)
