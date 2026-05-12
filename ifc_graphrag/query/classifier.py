from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


class QueryIntent(Enum):
    COUNT = "count"
    LIST = "list"
    PROPERTY_FILTER = "property_filter"
    QUANTITY_QUERY = "quantity_query"
    MATERIAL_QUERY = "material_query"
    SPATIAL_STOREY_QUERY = "spatial_storey_query"
    FUZZY_SEMANTIC_QUERY = "fuzzy_semantic_query"
    HYBRID_QUERY = "hybrid_query"
    UNKNOWN = "unknown"


@dataclass
class IntentResult:
    intent: QueryIntent
    confidence: float
    reasons: list[str]
    detected_terms: dict[str, list[str]] = field(default_factory=dict)
    llm_used: bool = False


_TERM_GROUPS: dict[str, list[str]] = {
    "count": [
        "how many", "count", "number of", "total number", "total",
    ],
    "list": [
        "list", "show", "find", "get", "which", "what",
    ],
    "property": [
        "external", "outside", "exterior",
        "internal", "inside", "interior",
        "load-bearing", "load bearing", "loadbearing", "structural",
        "non-load-bearing", "non load bearing",
        "fire rating", "fire rated", "fire resistance", "fire resistant",
        "acoustic rating", "acoustic",
        "isexternal", "loadbearing",
        "thermal",
    ],
    "quantity": [
        "area", "floor area", "wall area", "surface area",
        "volume", "net volume", "gross volume",
        "length", "height", "width", "thickness",
        "perimeter",
        "netfloorarea", "grossfloorarea", "netsidearea", "grosssidearea",
    ],
    "material": [
        "material", "materials",
        "concrete", "brick", "timber", "wood", "glass", "steel",
        "gypsum", "insulation", "plaster", "aluminium", "aluminum",
        "ceramic", "stone", "masonry",
    ],
    "spatial": [
        "storey", "storeys", "story", "stories",
        "floor", "level", "levels",
        "ground floor", "first floor", "second floor",
        "contained", "located", "location", "on each",
    ],
    "element": [
        "wall", "walls", "slab", "slabs", "door", "doors",
        "window", "windows", "beam", "beams", "column", "columns",
        "space", "spaces", "room", "rooms", "opening", "openings",
        "element", "elements", "component", "components",
    ],
    "fuzzy": [
        "renovate", "renovation", "renovat",
        "damaged", "damage",
        "defect", "defective",
        "condition", "bad condition",
        "bad", "problematic", "problem",
        "risk", "risky",
        "sustainable", "sustainability",
        "inspect", "inspection",
        "priority", "priorities",
        "issue", "issues",
        "performance",
        "related to",
        "seem", "seems", "may", "might", "could",
    ],
}

_INTENT_DEFINITIONS = """
                    count               — user asks how many / count / number of / total
                    list                — user asks to show/list/find elements without a specific filter
                    property_filter     — question filters on an IFC property (IsExternal, LoadBearing, FireRating…)
                    quantity_query      — question asks for a numeric quantity (area, volume, height, length…)
                    material_query      — question asks about materials (concrete, timber, steel, glass…)
                    spatial_storey_query — question asks about floor/storey/level/location
                    fuzzy_semantic_query — question needs semantic reasoning; cannot be answered by a direct graph query
                    hybrid_query        — question combines structured graph criteria AND fuzzy/semantic criteria
                    unknown             — question is too vague to classify
                    """.strip()

_FEW_SHOT_EXAMPLES = """
                    Q: How many walls are on each storey?         → count
                    Q: Which walls are external?                  → property_filter
                    Q: What is the area of each space?            → quantity_query
                    Q: Which walls use concrete?                  → material_query
                    Q: Which doors are on Level 2?               → spatial_storey_query
                    Q: List all beams.                            → list
                    Q: Which elements may need renovation?        → fuzzy_semantic_query
                    Q: Which external walls may need renovation?  → hybrid_query
                    Q: Tell me something about the building.      → unknown
                    """.strip()

_INTENT_EVIDENCE: dict[QueryIntent, dict] = {
    QueryIntent.COUNT: {"floor": 0.4, "bonus": {"element", "spatial"}},
    QueryIntent.LIST: {"floor": 0.4, "bonus": {"element"}},
    QueryIntent.PROPERTY_FILTER: {"floor": 0.4, "bonus": {"element", "list"}},
    QueryIntent.QUANTITY_QUERY: {"floor": 0.4, "bonus": {"element"}},
    QueryIntent.MATERIAL_QUERY: {"floor": 0.4, "bonus": {"element"}},
    QueryIntent.SPATIAL_STOREY_QUERY: {"floor": 0.35, "bonus": {"element"}},
    QueryIntent.FUZZY_SEMANTIC_QUERY: {"floor": 0.5, "bonus": {"element"}},
    QueryIntent.HYBRID_QUERY: {"floor": 0.55, "bonus": {"element", "property", "quantity", "material", "spatial", "count"}},
}

_BONUS_PER_GROUP = 0.2
_CONFIDENCE_CEILING = 0.9


def _compute_confidence(intent: QueryIntent, fired_groups: set[str]) -> float:
    if intent == QueryIntent.UNKNOWN:
        return 0.2
    evidence = _INTENT_EVIDENCE[intent]
    bonus = sum(_BONUS_PER_GROUP for g in evidence["bonus"] if g in fired_groups)
    return round(min(evidence["floor"] + bonus, _CONFIDENCE_CEILING), 2)


def _match_group(normalized: str, terms: list[str]) -> list[str]:
    matched = []
    for term in sorted(terms, key=len, reverse=True):
        if re.search(rf"\b{re.escape(term)}\b", normalized):
            matched.append(term)
    return matched


def _parse_llm_json(text: str) -> Optional[dict]:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    else:
        bare = re.search(r"\{[^{}]+\}", text, re.DOTALL)
        if bare:
            text = bare.group(0)
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None


class IntentClassifier:
    """
    Two-stage intent classifier.

    Stage 1 — rule-based keyword matching (free, instant).
    Stage 2 — LLM fallback, triggered when rule confidence < llm_threshold.
    """

    def __init__(
        self,
        llm_threshold: float = 0.6,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        self.llm_threshold = llm_threshold
        self._client: Optional[OpenAI] = None
        self._model: Optional[str] = None

        resolved_key = api_key or os.getenv("GROQ_API_KEY")
        if resolved_key:
            self._model = model or os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
            self._client = OpenAI(
                base_url=base_url or os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
                api_key=resolved_key,
            )

    def classify(self, question: str) -> IntentResult:
        result = self._classify_rules(question)

        if self._client and result.confidence < self.llm_threshold:
            llm_result = self._classify_llm(question, result)
            if llm_result is not None:
                return llm_result

        return result

    @staticmethod
    def is_structured(intent: QueryIntent) -> bool:
        return intent in {
            QueryIntent.COUNT,
            QueryIntent.LIST,
            QueryIntent.PROPERTY_FILTER,
            QueryIntent.QUANTITY_QUERY,
            QueryIntent.MATERIAL_QUERY,
            QueryIntent.SPATIAL_STOREY_QUERY,
        }

    @staticmethod
    def needs_vector_search(intent: QueryIntent) -> bool:
        return intent in {QueryIntent.FUZZY_SEMANTIC_QUERY, QueryIntent.HYBRID_QUERY}

    def _classify_rules(self, question: str) -> IntentResult:
        normalized = re.sub(r"\s+", " ", question.lower().strip())

        detected: dict[str, list[str]] = {
            group: _match_group(normalized, terms)
            for group, terms in _TERM_GROUPS.items()
        }

        has_count    = bool(detected["count"])
        has_list     = bool(detected["list"])
        has_property = bool(detected["property"])
        has_quantity = bool(detected["quantity"])
        has_material = bool(detected["material"])
        has_spatial  = bool(detected["spatial"])
        has_element  = bool(detected["element"])
        has_fuzzy    = bool(detected["fuzzy"])

        fired_groups = {k for k, v in detected.items() if v}
        structured_count = sum([has_count, has_property, has_quantity, has_material, has_spatial, has_element])

        reasons: list[str] = []
        intent: QueryIntent

        if has_fuzzy and structured_count >= 1:
            intent = QueryIntent.HYBRID_QUERY
            reasons.append("Fuzzy/semantic terms co-occur with structured terms.")
            for group, label in [
                (has_count, "Count"), (has_property, "Property"),
                (has_quantity, "Quantity"), (has_material, "Material"),
                (has_spatial, "Spatial/storey"),
            ]:
                if group:
                    reasons.append(f"{label} terms detected alongside fuzzy terms.")

        elif has_fuzzy:
            intent = QueryIntent.FUZZY_SEMANTIC_QUERY
            reasons.append("Fuzzy/semantic terms detected without strong structured terms.")

        elif has_count:
            intent = QueryIntent.COUNT
            reasons.append("Count terms detected.")
            if has_spatial:
                reasons.append("Spatial/storey terms also detected (group-by context).")

        elif has_quantity:
            intent = QueryIntent.QUANTITY_QUERY
            reasons.append("Quantity terms detected.")

        elif has_material:
            intent = QueryIntent.MATERIAL_QUERY
            reasons.append("Material terms detected.")

        elif has_property:
            intent = QueryIntent.PROPERTY_FILTER
            reasons.append("Property terms detected.")

        elif has_spatial:
            intent = QueryIntent.SPATIAL_STOREY_QUERY
            reasons.append("Spatial/storey terms detected.")

        elif has_list and has_element:
            intent = QueryIntent.LIST
            reasons.append("List/show terms detected with element labels.")

        else:
            intent = QueryIntent.UNKNOWN
            reasons.append("No recognisable intent pattern detected.")

        return IntentResult(
            intent=intent,
            confidence=_compute_confidence(intent, fired_groups),
            reasons=reasons,
            detected_terms={k: v for k, v in detected.items() if v},
        )

    def _classify_llm(self, question: str, rule_result: IntentResult) -> Optional[IntentResult]:
        system = f"""You are an intent classifier for an IFC building graph question-answering system.

            Intent definitions:
            {_INTENT_DEFINITIONS}

            Examples:
            {_FEW_SHOT_EXAMPLES}

            Respond with exactly one JSON object, no prose, no markdown:
            {{"intent": "<intent_value>", "confidence": <0.0-1.0>, "reason": "<one sentence>"}}

            Valid intent values: {", ".join(i.value for i in QueryIntent)}"""

        rule_hint = (
            f'The rule-based classifier guessed "{rule_result.intent.value}" '
            f"with confidence {rule_result.confidence}. "
            "Override it if you disagree."
        )

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": f"{rule_hint}\n\nQuestion: {question}"},
                ],
            )
            raw = response.choices[0].message.content or ""
        except Exception:
            return None

        parsed = _parse_llm_json(raw)
        if not parsed:
            return None

        try:
            intent = QueryIntent(parsed["intent"])
        except (KeyError, ValueError):
            return None

        confidence = float(parsed.get("confidence", 0.75))
        reason = str(parsed.get("reason", "LLM classification."))

        return IntentResult(
            intent=intent,
            confidence=round(min(confidence, 1.0), 2),
            reasons=[f"[LLM] {reason}", f"[Rules fallback was: {rule_result.intent.value} @ {rule_result.confidence}]"],
            detected_terms=rule_result.detected_terms,
            llm_used=True,
        )


if __name__ == "__main__":
    classifier = IntentClassifier()

    questions = [
        "How many walls are on each storey?",
        "Which walls are external?",
        "What is the area of each space?",
        "Which walls use concrete?",
        "Which external walls may need renovation?",
        "Find elements related to fire safety.",
        "List all doors.",
        "Tell me about the structural performance of columns on the upper floors.",
        "Are there any compliance issues with the fire-rated elements?",
        "is this model pretty",
    ]

    for q in questions:
        result = classifier.classify(q)
        source = "LLM" if result.llm_used else "rules"
        print(f"Q: {q}")
        print(f"  Intent:     {result.intent.value}  [{source}, conf={result.confidence}]")
        print(f"  Structured: {IntentClassifier.is_structured(result.intent)}")
        print(f"  VectorSrch: {IntentClassifier.needs_vector_search(result.intent)}")
        for r in result.reasons:
            print(f"  {r}")
        print()
