import json
import os
import re
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI
from neo4j import Driver

from ifc_graphrag.config import resolve_llm
from ifc_graphrag.constants import RELATIONSHIP_TYPES

load_dotenv()


class LLMQueryGenerator:
    """Converts a natural language question into a read-only Cypher query."""

    DANGEROUS_KEYWORDS = {
        "CREATE", "MERGE", "DELETE", "DETACH", "SET", "REMOVE", "DROP",
        "CALL", "LOAD CSV", "FOREACH", "ALTER", "GRANT", "DENY", "REVOKE",
        "USE", "CREATE INDEX", "CREATE CONSTRAINT",
    }

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        driver: Optional[Driver] = None,
        database: str = "neo4j",
        system_prompt: Optional[str] = None,
    ):
        self._custom_system_prompt = system_prompt
        # Pre-check only (QueryValidator is authoritative); engines on other
        # schemas replace this with their live relationship types.
        self.allowed_relationships = set(RELATIONSHIP_TYPES)
        self.model, self.base_url, self.api_key = resolve_llm(model, base_url, api_key)
        if not self.api_key:
            raise ValueError("No LLM API key is set (LLM_API_KEY / GROQ_API_KEY).")
        self.temperature = temperature
        self.driver = driver
        self.database = database

        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def resolve_db_values(self, question: str, candidates: dict, sample_names: list = None) -> dict:
        """
        Maps user query terms (any language) to actual DB values.

        candidates:    {'Material.name': ['混凝土', ...], 'Property.name': ['IsExternal', ...]}
        sample_names:  representative element names from the DB for CONTAINS fallback

        Returns matched candidate fields plus optionally 'Element.name_contains' keywords.
        """
        if not candidates and not sample_names:
            return {}

        fields_text = ""
        for field, values in (candidates or {}).items():
            if values:
                fields_text += f"\n{field}:\n" + "\n".join(f"  - {v}" for v in values[:100])

        names_text = ""
        if sample_names:
            names_text = "\n\nSample element names (for substring/CONTAINS fallback):\n"
            names_text += "\n".join(f"  - {n}" for n in sample_names[:30])

        if not fields_text and not names_text:
            return {}

        prompt = (
            f"User question: {question}\n"
            + (f"\nAvailable DB field values:{fields_text}" if fields_text else "")
            + names_text
            + "\n\nReturn JSON with:\n"
            + ("- For each DB field: list the values that match the user's question "
               "(consider translations across languages, e.g. 'concrete' → '混凝土').\n"
               if fields_text else "")
            + ("- 'Element.name_contains': list of short substrings (≤20 chars each) from the "
               "sample names that would identify matching elements via a CONTAINS filter.\n"
               if names_text else "")
            + "Only include fields/keywords with clear matches. Return {} if nothing matches."
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0.0,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a multilingual database value resolver. "
                            "Match user intent to actual database values and element name patterns "
                            "across languages. Return valid JSON only."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            raw = response.choices[0].message.content or ""
        except Exception:
            return {}

        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not json_match:
            return {}

        try:
            parsed = json.loads(json_match.group())
        except (json.JSONDecodeError, ValueError):
            return {}

        result = {}
        candidate_sets = {f: set(v) for f, v in (candidates or {}).items()}

        _GENERIC_ELEMENT_TERMS = {
            "wall", "walls", "牆", "外牆", "內牆",
            "slab", "slabs", "floor", "floors",
            "door", "doors", "window", "windows",
            "beam", "beams", "column", "columns",
            "space", "spaces", "room", "rooms",
            "stair", "stairs", "railing", "railings",
            "element", "elements",
        }

        for field, matched in parsed.items():
            if not isinstance(matched, list):
                continue
            if field == "Element.name_contains":
                keywords = [
                    kw.strip() for kw in matched
                    if isinstance(kw, str)
                    and kw.strip()
                    and kw.strip().lower() not in _GENERIC_ELEMENT_TERMS
                ]
                if keywords:
                    result["Element.name_contains"] = keywords
            elif field in candidate_sets:
                valid = [v for v in matched if v in candidate_sets[field]]
                if valid:
                    result[field] = valid

        return result

    _FIELD_CYPHER_HINT = {
        "Element.sem_material":  "use with: e.sem_material IN [...]  ← English normalized values only",
        "Element.sem_shape":     "use with: e.sem_shape IN [...]",
        "Material.name":         "use with: m.name IN [...] via HAS_MATERIAL traversal only",
        "Property.name":         "use with: p.name IN [...] via HAS_PROPERTY traversal only",
        "Element.name_contains": "use with: OR toLower(e.name) CONTAINS '...'",
    }

    def build_resolved_values_context(self, resolved_values: dict) -> str:
        if not resolved_values:
            return ""
        lines = [
            "Resolved database values (IMPORTANT: use each field's values ONLY with "
            "the indicated Cypher property — do NOT mix them):"
        ]
        for field, values in resolved_values.items():
            if not values:
                continue
            hint = self._FIELD_CYPHER_HINT.get(field, "")
            lines.append(f"\n{field}{'  ← ' + hint if hint else ''}:")
            for value in values:
                lines.append(f"- {value}")
        return "\n".join(lines)

    def generate_cypher(
        self,
        question: str,
        schema_context,
        resolved_values: Optional[dict] = None,
        max_retries: int = 3,
        feedback: Optional[str] = None,
    ) -> str:
        prompt = self._build_prompt(question, schema_context, resolved_values)
        messages = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": prompt},
        ]
        if feedback:
            messages.append({"role": "user", "content": feedback})

        last_error = None
        for _ in range(max_retries):
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                messages=messages,
            )

            raw_text = response.choices[0].message.content or ""
            cypher = self._extract_cypher(raw_text)

            try:
                self._validate_read_only_cypher(cypher)
                return cypher
            except ValueError as e:
                last_error = e
                messages.append({"role": "assistant", "content": raw_text})
                messages.append({
                    "role": "user",
                    "content": (
                        f"That query is invalid: {e}\n"
                        f"Schema context:{schema_context}\n"
                        "Rewrite the query using only the schema context. Return only Cypher."
                    ),
                })

        raise ValueError(f"Failed to generate valid Cypher after {max_retries} attempts: {last_error}")

    def _system_prompt(self) -> str:
        if self._custom_system_prompt:
            return self._custom_system_prompt
        return """
        You are a Cypher query generator for a Neo4j graph built from IFC building data.
        Return exactly one read-only Cypher query. No markdown, no explanation.

        Allowed: MATCH, OPTIONAL MATCH, WHERE, WITH, UNWIND, RETURN, ORDER BY, LIMIT.
        Forbidden: CREATE, MERGE, DELETE, DETACH DELETE, SET, REMOVE, DROP, LOAD CSV, CALL dbms, CALL apoc.

        Rules:
        - The schema context starts with an "Element types present in this model" section.
          Use ONLY those labels. Never use a label absent from that list.
        - Use only labels/relationships from the schema context. Do not invent them.
        - Property.value / Quantity.value hold the stored values. Use LIMIT 50 unless aggregating.
        - Use toLower(toString(...)) for text matching.
        - Prefer sem_* fields (pre-computed on nodes) over HAS_MATERIAL/HAS_PROPERTY traversal when listed in schema.
        - Resolved field values: use each ONLY with its designated Cypher property (hint shown inline).
        sem_material values are English-normalized — never use Chinese strings there.
        If both sem_material and Material.name are resolved, prefer sem_material (skip HAS_MATERIAL).
        Element.name_contains keywords → OR toLower(e.name) CONTAINS 'kw'. Never use generic type words (wall, slab…) as CONTAINS keywords.
        - After WITH, only listed variables are in scope — aggregate with COLLECT before WITH if needed.
        - Don't mix lookup types: material query → Material traversal; property query → Property traversal.
        - For queries that return individual elements (not pure aggregations like COUNT(*)), always include
          the element's global_id in the RETURN clause (e.g. RETURN e.global_id, e.name, ...).
          This enables 3D highlighting. Skip global_id only when the query is purely about counts or statistics.
        - In a RETURN with an aggregation (COUNT/SUM/AVG/MIN/MAX/COLLECT), ORDER BY may ONLY reference
          variables that are also listed in that RETURN clause. Never order by an ungrouped property
          (e.g. w.name) unless it is itself one of the RETURN columns.

        Aggregation (no per-element ORDER BY target available):
        Q: How many windows are there?
        MATCH (w:Window) RETURN COUNT(w) AS window_count

        Q: How many walls are on each storey?
        MATCH (s:Storey)-[:CONTAINS]->(w:Wall) RETURN s.name, COUNT(w) AS wall_count ORDER BY s.name LIMIT 50

        sem_* (prefer when available):
        Q: Which walls are external?
        MATCH (w:Wall) WHERE w.sem_is_external = true
        RETURN w.global_id, w.name, w.sem_is_external_conf AS confidence ORDER BY w.name LIMIT 50

        Q: Which walls use concrete?
        MATCH (w:Wall) WHERE w.sem_material IN ['concrete','reinforced_concrete','cast_in_place_concrete']
        RETURN w.global_id, w.name, w.sem_material AS material ORDER BY w.name LIMIT 50

        Fallback (when sem_* absent):
        Q: Which walls are external?
        MATCH (w:Wall) OPTIONAL MATCH (w)-[:HAS_PROPERTY]->(p:Property)
        WITH w, COLLECT(p) AS props
        WHERE ANY(p IN props WHERE toLower(p.name)='isexternal' AND toLower(toString(p.value))='true')
        OR toLower(w.name) CONTAINS '外牆'
        RETURN w.global_id, w.name ORDER BY w.name LIMIT 50

        Q: Which walls use concrete?
        MATCH (w:Wall)-[:HAS_MATERIAL]->(m:Material)
        WHERE m.name IN ['混凝土','混凝土，現場澆注'] OR toLower(w.name) CONTAINS 'rc'
        RETURN w.global_id, w.name, COLLECT(DISTINCT m.name) AS materials ORDER BY w.name LIMIT 50
        """.strip()

    def _build_prompt(self, question: str, schema_context, resolved_values: Optional[dict] = None) -> str:
        if isinstance(schema_context, dict):
            schema_text = schema_context.get("schema", str(schema_context))
        else:
            schema_text = schema_context

        resolved_text = self.build_resolved_values_context(resolved_values or {})

        parts = [f"Graph schema context:\n{schema_text}"]
        if resolved_text:
            parts.append(resolved_text)
        parts.append(f"User question:\n{question}")
        parts.append("Generate one read-only Cypher query.\nReturn only the Cypher query.")

        return "\n\n".join(parts)

    def _extract_cypher(self, text: str) -> str:
        """Strips markdown fences and leading prose from LLM output."""
        text = text.strip()

        fenced_match = re.search(r"```(?:cypher)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
        if fenced_match:
            text = fenced_match.group(1).strip()

        text = re.sub(r"^cypher\s*:\s*", "", text, flags=re.IGNORECASE).strip()

        match = re.search(r"\b(MATCH|OPTIONAL MATCH|WITH|UNWIND)\b", text, flags=re.IGNORECASE)
        if match:
            text = text[match.start():].strip()

        return text

    def _contains_forbidden_keyword(self, cypher: str, keyword: str) -> bool:
        if " " in keyword:
            pattern = r"\b" + r"\s+".join(map(re.escape, keyword.split())) + r"\b"
        else:
            pattern = r"\b" + re.escape(keyword) + r"\b"
        return bool(re.search(pattern, cypher, flags=re.IGNORECASE))

    def _validate_read_only_cypher(self, cypher: str):
        if not cypher:
            raise ValueError("Generated Cypher is empty.")

        for keyword in self.DANGEROUS_KEYWORDS:
            if self._contains_forbidden_keyword(cypher, keyword):
                raise ValueError(f"Unsafe Cypher generated. Blocked keyword: {keyword}\n\n{cypher}")

        if ";" in cypher.strip().rstrip(";"):
            raise ValueError(f"Multiple Cypher statements are not allowed.\n\n{cypher}")

        allowed_starts = ("MATCH", "OPTIONAL MATCH", "WITH", "UNWIND")
        if not cypher.upper().startswith(allowed_starts):
            raise ValueError(f"Generated Cypher must start with a read-only clause.\n\n{cypher}")

        for rel_group in re.findall(r"\[[^\]]*:\s*([A-Z_|\s]+)\]", cypher.upper()):
            for rel in re.split(r"\s*\|\s*", rel_group):
                rel = rel.strip()
                if rel and rel not in self.allowed_relationships:
                    raise ValueError(f"Generated Cypher uses unknown relationship type: {rel}\n\n{cypher}")

        if "RETURN" not in cypher.upper():
            raise ValueError(f"Generated Cypher must contain RETURN.\n\n{cypher}")


if __name__ == "__main__":
    from neo4j import GraphDatabase
    from ifc_graphrag.config import Config
    from ifc_graphrag.query.schema_retriever import SchemaRetriever

    cfg = Config.from_env()
    driver = GraphDatabase.driver(cfg.neo4j_uri, auth=(cfg.neo4j_user, cfg.neo4j_password))

    retriever = SchemaRetriever(driver, database=cfg.neo4j_database)
    schema_context = retriever.get_context()

    generator = LLMQueryGenerator(
        model=cfg.llm_model,
        base_url=cfg.llm_base_url,
        api_key=cfg.llm_api_key,
        driver=driver,
        database=cfg.neo4j_database,
    )

    for q in [
        "Which walls use concrete?",
        "Which external walls are reinforced concrete?",
        "What are the beam sizes?",
        "How many columns are on each storey?",
    ]:
        print(f"\nQ: {q}")
        print(generator.generate_cypher(q, schema_context))

    driver.close()
