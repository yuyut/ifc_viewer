"""Scripted stand-in for an OpenAI-compatible client (planner, Cypher generator, answer)."""

from __future__ import annotations

import itertools
import json
from types import SimpleNamespace

_ids = itertools.count(1)


def tool(name: str, **arguments) -> dict:
    return {"tool": name, "arguments": arguments}


def _response(content=None, tool_calls=None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                           usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))


class FakeLLM:
    """
    planner: list of tool(...) actions, consumed one per planner call; when the
             list is exhausted the planner answers (no tool call).
             repeat_last=True keeps issuing the last action forever.
    cypher:  list of Cypher strings returned to the Cypher generator, in order
             (the last one repeats).
    answer:  text returned for the final answer call.
    Every request is recorded in .requests for isolation checks.
    """

    def __init__(self, planner=(), cypher=(), answer="ANSWER", repeat_last=False):
        self.planner = list(planner)
        self.cypher = list(cypher)
        self.answer = answer
        self.repeat_last = repeat_last
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        system = kwargs["messages"][0]["content"]
        if "tools" in kwargs:
            if not self.planner:
                return _response(content="DONE")
            action = self.planner[0] if (self.repeat_last and len(self.planner) == 1) else self.planner.pop(0)
            call = SimpleNamespace(id=f"call_{next(_ids)}", type="function",
                                   function=SimpleNamespace(name=action["tool"],
                                                            arguments=json.dumps(action["arguments"], ensure_ascii=False)))
            return _response(tool_calls=[call])
        if "Cypher query generator" in system:
            q = self.cypher.pop(0) if len(self.cypher) > 1 else (self.cypher[0] if self.cypher else "")
            return _response(content=q)
        return _response(content=self.answer)

    def all_text(self) -> str:
        """Everything the LLM was shown (system prompts, tool schemas, tool results)."""
        parts = []
        for r in self.requests:
            parts += [str(m.get("content", "")) for m in r["messages"]]
            if "tools" in r:
                parts.append(json.dumps(r["tools"], ensure_ascii=False))
        return "\n".join(parts)
