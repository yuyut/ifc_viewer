from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

try:
    import neo4j
    from neo4j import Driver
except ImportError:
    neo4j = None  # type: ignore
    Driver = None  # type: ignore

from ifc_graphrag.constants import GRAPH_LABELS, RELATIONSHIP_TYPES

_ALLOWED_STARTS: tuple[str, ...] = ("MATCH", "OPTIONAL MATCH", "WITH", "UNWIND")

# Ordered most-specific → least-specific so multi-word patterns
# consume their span before single-word sub-patterns can fire.
_FORBIDDEN_PATTERNS: list[tuple[str, str]] = [
    (r"\bCREATE\s+INDEX\b",      "CREATE INDEX"),
    (r"\bCREATE\s+CONSTRAINT\b", "CREATE CONSTRAINT"),
    (r"\bCALL\s+DBMS\b",         "CALL DBMS"),
    (r"\bCALL\s+APOC\b",         "CALL APOC"),
    (r"\bCALL\s*\{",             "CALL {"),
    (r"\bDETACH\s+DELETE\b",     "DETACH DELETE"),
    (r"\bLOAD\s+CSV\b",          "LOAD CSV"),
    (r"\bFOREACH\b",             "FOREACH"),
    (r"\bALTER\b",               "ALTER"),
    (r"\bGRANT\b",               "GRANT"),
    (r"\bDENY\b",                "DENY"),
    (r"\bREVOKE\b",              "REVOKE"),
    (r"\bSTART\b",               "START"),
    (r"\bUSE\b",                 "USE"),
    (r"\bCREATE\b",              "CREATE"),
    (r"\bMERGE\b",               "MERGE"),
    (r"\bDELETE\b",              "DELETE"),
    (r"\bSET\b",                 "SET"),
    (r"\bREMOVE\b",              "REMOVE"),
    (r"\bDROP\b",                "DROP"),
    (r"\bCALL\b",                "CALL"),
]

_AGGREGATION_FUNCS: frozenset[str] = frozenset({"count", "sum", "avg", "min", "max", "collect"})
_AGG_START_RE = re.compile(
    r"^(?:" + "|".join(_AGGREGATION_FUNCS) + r")\s*\(",
    re.IGNORECASE,
)

_NODE_LABEL_RE = re.compile(
    r"\((?:[a-zA-Z_]\w*)?\s*:\s*((?:[A-Za-z][A-Za-z0-9_]*)(?::[A-Za-z][A-Za-z0-9_]*)*)"
)

_REL_TYPE_RE = re.compile(
    r"\[\s*\w*\s*:\s*([A-Z_]+(?:\s*\|\s*[A-Z_]+)*)\s*\]",
    re.IGNORECASE,
)

_NAME_COMPARISON_RE = re.compile(
    r"""(?:toLower\s*\(\s*(\w+)\.(?:name|full_name)\s*\)|(\w+)\.(?:name|full_name))"""
    r"""\s*(?:=|CONTAINS)\s*['"]([^'"]+)['"]""",
    re.IGNORECASE,
)


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    """Split text on sep, ignoring occurrences inside parentheses."""
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in text:
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth -= 1
            buf.append(ch)
        elif ch == sep and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    return [p for p in parts if p]


def _extract_return_content(cypher: str) -> str:
    upper = cypher.upper()
    pos = upper.rfind("RETURN")
    if pos == -1:
        return ""
    after = cypher[pos + len("RETURN"):].strip()
    for stopper in (" ORDER ", " LIMIT ", " SKIP "):
        idx = after.upper().find(stopper)
        if idx != -1:
            after = after[:idx]
    return after.strip()


def _is_aggregation_only(cypher: str) -> bool:
    content = _extract_return_content(cypher)
    if not content:
        return False
    content = re.sub(r"^\s*DISTINCT\s+", "", content, flags=re.IGNORECASE)
    columns = _split_top_level(content)
    if not columns:
        return False
    return all(_AGG_START_RE.match(col) for col in columns)


@dataclass
class ValidationResult:
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    cypher: str = ""


class QueryValidator:
    """
    Validates LLM-generated Cypher before execution.

    Checks (in order):
    1. Non-empty.
    2. Starts with a read-only clause.
    3. Contains RETURN.
    4. No forbidden write/admin keywords.
    5. No multiple statements (semicolons).
    6. Only allowed relationship types.
    7. Only allowed node labels.
    8. Known property names (warning only).
    9. Known quantity names (warning only).
    10. LIMIT present, unless aggregation-only (warning when require_limit=True).
    11. EXPLAIN passes against Neo4j (optional, when driver provided).
    """

    def __init__(
        self,
        allowed_labels: Optional[set[str]] = None,
        allowed_relationships: Optional[set[str]] = None,
        allowed_property_names: Optional[set[str]] = None,
        allowed_quantity_names: Optional[set[str]] = None,
        driver: Optional[Driver] = None,
        database: str = "neo4j",
        require_limit: bool = True,
        default_limit: int = 50,
    ):
        self.allowed_labels = allowed_labels or set(GRAPH_LABELS)
        self.allowed_relationships = allowed_relationships or set(RELATIONSHIP_TYPES)
        self.allowed_property_names = allowed_property_names
        self.allowed_quantity_names = allowed_quantity_names
        self.driver = driver
        self.database = database
        self.require_limit = require_limit
        self.default_limit = default_limit

    def validate(self, cypher: str, run_explain: bool = True) -> ValidationResult:
        result = ValidationResult(is_valid=True, cypher=cypher)

        for check in [
            self._check_non_empty,
            self._check_allowed_start,
            self._check_forbidden_keywords,
            self._check_has_return,
            self._check_multiple_statements,
            self._check_relationships,
            self._check_labels,
        ]:
            check(cypher, result)
            if result.errors:
                result.is_valid = False
                return result

        self._check_name_hints(cypher, result)
        self._check_limit(cypher, result)

        if run_explain and self.driver:
            self._run_explain(cypher, result)
            if result.errors:
                result.is_valid = False

        return result

    def ensure_valid(self, cypher: str, run_explain: bool = True) -> str:
        result = self.validate(cypher, run_explain=run_explain)
        if not result.is_valid:
            raise ValueError("Invalid Cypher:\n" + "\n".join(f"  - {e}" for e in result.errors))
        return cypher

    def add_default_limit(self, cypher: str) -> str:
        if re.search(r"\bLIMIT\b", cypher, re.IGNORECASE):
            return cypher
        if _is_aggregation_only(cypher):
            return cypher
        return cypher.rstrip() + f"\nLIMIT {self.default_limit}"

    def _check_non_empty(self, cypher: str, result: ValidationResult) -> None:
        if not cypher or not cypher.strip():
            result.errors.append("Cypher query is empty.")

    def _check_allowed_start(self, cypher: str, result: ValidationResult) -> None:
        stripped = cypher.lstrip().upper()
        if not stripped.startswith(_ALLOWED_STARTS):
            first_word = cypher.split()[0] if cypher.split() else ""
            result.errors.append(
                f"Query must start with one of {_ALLOWED_STARTS}. Got: {first_word!r}"
            )

    def _check_has_return(self, cypher: str, result: ValidationResult) -> None:
        if not re.search(r"\bRETURN\b", cypher, re.IGNORECASE):
            result.errors.append("Query must contain a RETURN clause.")

    def _check_forbidden_keywords(self, cypher: str, result: ValidationResult) -> None:
        upper = cypher.upper()
        consumed: list[tuple[int, int]] = []

        for pattern, name in _FORBIDDEN_PATTERNS:
            for m in re.finditer(pattern, upper):
                start, end = m.start(), m.end()
                if any(s <= start and end <= e for s, e in consumed):
                    continue
                result.errors.append(f"Forbidden keyword: {name}")
                consumed.append((start, end))

    def _check_multiple_statements(self, cypher: str, result: ValidationResult) -> None:
        if ";" in cypher:
            result.errors.append("Query contains a semicolon — multiple statements are not allowed.")

    def _check_relationships(self, cypher: str, result: ValidationResult) -> None:
        for match in _REL_TYPE_RE.finditer(cypher.upper()):
            for rel in re.split(r"\s*\|\s*", match.group(1)):
                rel = rel.strip()
                if rel and rel not in self.allowed_relationships:
                    result.errors.append(
                        f"Unknown relationship type: {rel}. "
                        f"Allowed: {sorted(self.allowed_relationships)}"
                    )

    def _check_labels(self, cypher: str, result: ValidationResult) -> None:
        for match in _NODE_LABEL_RE.finditer(cypher):
            for label in match.group(1).split(":"):
                label = label.strip()
                if label and label not in self.allowed_labels:
                    result.errors.append(
                        f"Unknown node label: {label!r}. "
                        f"Allowed: {sorted(self.allowed_labels)}"
                    )

    def _check_name_hints(self, cypher: str, result: ValidationResult) -> None:
        if not self.allowed_property_names and not self.allowed_quantity_names:
            return
        known: set[str] = set()
        if self.allowed_property_names:
            known |= {n.lower() for n in self.allowed_property_names}
        if self.allowed_quantity_names:
            known |= {n.lower() for n in self.allowed_quantity_names}

        # Only warn for variables bound to :Property or :Quantity nodes to avoid
        # false positives on element name filters like w.name CONTAINS 'RC'.
        property_vars = {m.lower() for m in re.findall(r'\((\w+)\s*:\s*Property\b', cypher, re.IGNORECASE)}
        quantity_vars = {m.lower() for m in re.findall(r'\((\w+)\s*:\s*Quantity\b', cypher, re.IGNORECASE)}
        pq_vars = property_vars | quantity_vars

        for m in _NAME_COMPARISON_RE.finditer(cypher):
            var = (m.group(1) or m.group(2) or "").lower()
            value = m.group(3)
            if pq_vars and var not in pq_vars:
                continue
            if value.lower() not in known:
                result.warnings.append(
                    f"Name {value!r} is not in the known property/quantity list. "
                    "It may still exist in the graph — verify with SchemaRetriever."
                )

    def _check_limit(self, cypher: str, result: ValidationResult) -> None:
        if not self.require_limit:
            return
        if re.search(r"\bLIMIT\b", cypher, re.IGNORECASE):
            return
        if _is_aggregation_only(cypher):
            return
        result.warnings.append(
            f"Query has no LIMIT clause. Consider adding LIMIT {self.default_limit} "
            "to avoid large result sets."
        )

    def _run_explain(self, cypher: str, result: ValidationResult) -> None:
        with self.driver.session(
            database=self.database,
            notifications_min_severity=neo4j.NotificationMinimumSeverity.OFF,
        ) as session:
            try:
                session.run(f"EXPLAIN {cypher}").consume()
            except Exception as exc:
                result.errors.append(f"Neo4j syntax error (EXPLAIN): {exc}")


if __name__ == "__main__":
    from ifc_graphrag.query.schema_dictionary import SchemaDictionary

    sd = SchemaDictionary()
    validator = QueryValidator(
        allowed_property_names=sd.get_all_known_property_names(),
        allowed_quantity_names=sd.get_all_known_quantity_names(),
    )

    cases: list[tuple[str, str]] = [
        ("Valid: property filter", "MATCH (w:Wall)-[:HAS_PROPERTY]->(p:Property) WHERE toLower(p.name) = 'isexternal' AND p.value = 'true' RETURN w.name, p.value LIMIT 50"),
        ("Valid: simple", "MATCH (w:Wall) RETURN w.name LIMIT 50"),
        ("Valid: aggregation no LIMIT", "MATCH (s:Storey)-[:CONTAINS]->(d:Door) RETURN s.name, COUNT(d) AS door_count ORDER BY s.name"),
        ("Invalid: DELETE", "MATCH (w:Wall) DELETE w"),
        ("Invalid: CREATE", "CREATE (n:Wall {name: 'New'})"),
        ("Invalid: unknown rel", "MATCH (w:Wall)-[:UNKNOWN_REL]->(m:Material) RETURN w.name LIMIT 10"),
        ("Invalid: unknown label", "MATCH (x:UnknownLabel) RETURN x LIMIT 10"),
        ("Warning: missing LIMIT", "MATCH (w:Wall)-[:HAS_MATERIAL]->(m:Material) RETURN w.name, m.name"),
    ]

    for label, cypher in cases:
        result = validator.validate(cypher, run_explain=False)
        status = "VALID" if result.is_valid else "INVALID"
        print(f"[{status}] {label}")
        for err in result.errors:
            print(f"  ERROR: {err}")
        for warn in result.warnings:
            print(f"  WARN:  {warn}")
        print()
