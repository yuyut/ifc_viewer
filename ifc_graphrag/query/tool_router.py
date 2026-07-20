from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Optional

from dotenv import load_dotenv
from openai import OpenAI

from ifc_graphrag.constants import RELATIONSHIP_TYPES
from ifc_graphrag.query.schema_retriever import SchemaRetriever

load_dotenv()

_FALLBACK = "generate_cypher"


@dataclass
class ToolCall:
    tool_name: str
    arguments: dict = field(default_factory=dict)


_SYSTEM_PROMPT = """
You are a tool-selection router for a question-answering system over an IFC
building model stored as a Neo4j graph. Given a user question (any language),
call exactly one of the provided tools with the best arguments you can infer.

Guidance:
- find_elements: list/count/filter questions about building elements (walls, doors,
  slabs, beams, columns, ...) by type, storey, IsExternal/LoadBearing, or material.
  Set count_only=true for "how many" questions that are NOT grouped/broken down by
  storey or category (e.g. "how many walls?" -> count_only=true; "how many walls per
  storey?" is grouped, use generate_cypher instead since find_elements can't group).
- get_model_summary: overall project/model rollup questions ("summarize the model",
  "what's in this model").
- get_element: the question is about ONE specific, identifiable element ("tell me
  about X", "describe X", "what is X"). Put the element's name or a distinctive
  substring of it in name_contains.
- get_relationship_paths: the question asks what a specific element is connected to,
  touches, or adjoins. Put the element's name/substring in name_contains.
- generate_cypher: nothing above fits — grouped/aggregated counts, sums of area or
  volume or other quantities, or anything else needing a custom graph query.
- unsupported_semantic_query: the question requires subjective/visual judgment with
  no corresponding structured field in this graph (e.g. "which walls look damaged",
  "which elements need renovation"). Only use this when no structured filter in
  find_elements could plausibly answer it — prefer find_elements whenever a real
  field applies (e.g. "which walls are external" is find_elements, not this).

Only use enum values exactly as given in a field's schema — those are the values
that actually exist in this specific model. Never invent a value not in an enum.
Only pass arguments that are actually defined in the chosen tool's schema — never
add extra fields.

Examples:
Q: How many walls are there?              -> find_elements(element_type="Wall", count_only=true)
Q: How many doors are external?            -> find_elements(element_type="Door", is_external=true, count_only=true)
Q: List all beams.                         -> find_elements(element_type="Beam")
Q: Which walls use concrete?               -> find_elements(element_type="Wall", material=<matching enum value>)
Q: Which doors are on Level 2?             -> find_elements(element_type="Door", storey_name="Level 2")
Q: Summarize the model.                    -> get_model_summary()
Q: What's in this project?                 -> get_model_summary()
Q: Tell me about wall 21002.               -> get_element(name_contains="21002")
Q: Describe the slurry wall on level -1.   -> get_element(name_contains="Slurry wall")
Q: What is connected to that wall?         -> get_relationship_paths(name_contains="that wall")
Q: What does this beam touch?              -> get_relationship_paths(name_contains="this beam")
Q: How many walls are on each storey?      -> generate_cypher()  (grouped — find_elements can't group)
Q: What is the total floor area?           -> generate_cypher()  (quantity sum — no such tool)
Q: Which walls may need renovation?        -> unsupported_semantic_query(reason="...")
""".strip()


class ToolRouter:
    """
    Replaces keyword-based intent classification: one LLM function-calling
    request per question, choosing which tool answers it and with what
    arguments. Enums built from live SchemaRetriever data constrain the
    grounded fields (element_type, storey_name, material) so the model can't
    select a value that doesn't exist in the current graph.

    Fails open to ToolCall("generate_cypher") on any error — a missing API
    key, an API failure, a malformed/missing tool call, or an unrecognized
    tool name — so a flaky small model never breaks the whole pipeline; the
    existing LLM-Cypher path is the reliability floor.
    """

    def __init__(
        self,
        retriever: SchemaRetriever,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        self._retriever = retriever
        self._client: Optional[OpenAI] = None
        self._model: Optional[str] = None

        resolved_key = api_key or os.getenv("GROQ_API_KEY")
        if resolved_key:
            self._model = model or os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
            self._client = OpenAI(
                base_url=base_url or os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
                api_key=resolved_key,
            )

    def select_tool(self, question: str) -> ToolCall:
        if self._client is None:
            return ToolCall(_FALLBACK)

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                temperature=0.0,
                tools=self._build_tool_schemas(),
                tool_choice="required",
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
            )
            calls = response.choices[0].message.tool_calls
            if not calls:
                return ToolCall(_FALLBACK)

            call = calls[0]
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except (json.JSONDecodeError, ValueError):
                return ToolCall(_FALLBACK)

            if not isinstance(arguments, dict):
                return ToolCall(_FALLBACK)

            return ToolCall(call.function.name, arguments)

        except Exception:
            return ToolCall(_FALLBACK)

    def _build_tool_schemas(self) -> list[dict]:
        element_types = sorted(self._retriever.element_type_inventory.keys())
        storey_names = sorted(self._retriever.storey_names)
        materials = sorted(set(
            list(self._retriever.material_names)
            + list(self._retriever.sem_field_values.get("sem_material", []))
        ))

        def _enum_field(json_type: str, description: str, values: list[str]) -> dict:
            field: dict[str, Any] = {"type": json_type, "description": description}
            if values:
                field["enum"] = values
            return field

        find_elements_props: dict[str, Any] = {
            "element_type": _enum_field("string", "Element category to filter to.", element_types),
            "storey_name": _enum_field("string", "Storey/floor/level name to filter to.", storey_names),
            "is_external": {"type": "boolean", "description": "Filter to external (true) or internal (false) elements."},
            "load_bearing": {"type": "boolean", "description": "Filter to load-bearing (true) or non-load-bearing (false) elements."},
            "material": _enum_field("string", "Material to filter to.", materials),
            "name_contains": {"type": "string", "description": "Substring to match against element names."},
            "count_only": {"type": "boolean", "description": "True for an exact total count instead of a row list."},
        }

        return [
            {
                "type": "function",
                "function": {
                    "name": "find_elements",
                    "description": "List or count building elements matching filters.",
                    "parameters": {"type": "object", "properties": find_elements_props},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_model_summary",
                    "description": (
                        "Overall project/model rollup: element counts by category and storey. "
                        "Use for 'summarize the model', 'what's in this project', 'give me an overview' — "
                        "questions about the WHOLE model, not a specific element or filtered subset."
                    ),
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_element",
                    "description": (
                        "Full detail (materials, properties, quantities) on ONE specific, named element. "
                        "Use whenever the question names or references a single element and asks to "
                        "'tell me about', 'describe', 'what is', or give details/info on it — "
                        "even if you're not 100% sure of the exact name, put your best guess substring "
                        "in name_contains rather than choosing a different tool."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name_contains": {"type": "string", "description": "Name or distinctive substring identifying the element."},
                        },
                        "required": ["name_contains"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_relationship_paths",
                    "description": (
                        "What a specific element connects to, touches, or adjoins. Use for "
                        "'what is connected to X', 'what does X touch', 'what's adjacent to X' — "
                        "put your best guess for the element's name/substring in name_contains."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name_contains": {"type": "string", "description": "Name or distinctive substring identifying the element."},
                            "relationship_types": {
                                "type": "array",
                                "items": {"type": "string", "enum": sorted(RELATIONSHIP_TYPES)},
                                "description": "Optional: narrow to specific relationship types.",
                            },
                        },
                        "required": ["name_contains"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "generate_cypher",
                    "description": (
                        "Last-resort fallback ONLY for what no other tool above can express: counts "
                        "GROUPED/broken down by storey or category, sums of a quantity like area or "
                        "volume, or anything else genuinely custom. Takes no arguments — do not invent "
                        "any. Do not use this if find_elements, get_model_summary, get_element, or "
                        "get_relationship_paths could answer the question."
                    ),
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "unsupported_semantic_query",
                    "description": "The question requires subjective/visual judgment with no corresponding structured field in this graph.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "reason": {"type": "string", "description": "Brief explanation of why this can't be answered from structured data."},
                        },
                        "required": ["reason"],
                    },
                },
            },
        ]


if __name__ == "__main__":
    from neo4j import GraphDatabase
    from ifc_graphrag.config import Config

    cfg = Config.from_env()
    driver = GraphDatabase.driver(cfg.neo4j_uri, auth=(cfg.neo4j_user, cfg.neo4j_password))
    retriever = SchemaRetriever(driver, database=cfg.neo4j_database)
    router = ToolRouter(retriever, model=cfg.llm_model, base_url=cfg.llm_base_url, api_key=cfg.llm_api_key)

    for q in [
        "Which walls are external?",
        "How many walls are there?",
        "How many walls are on each storey?",
        "Summarize the model",
        "Tell me about wall 21002",
        "What is connected to that wall?",
        "Which walls look damaged?",
    ]:
        call = router.select_tool(q)
        print(f"{q!r} -> {call.tool_name}({call.arguments})")

    driver.close()
