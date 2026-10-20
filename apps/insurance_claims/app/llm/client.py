"""LLM interface used by the agent.

An LLM client does two things per turn:
  extract(): caller message -> Extraction (structured, schema-validated)
  respond(): TurnPlan -> reply text
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from app.llm.schemas import Extraction
from app.sop.plan import TurnPlan


class LLMError(Exception):
    pass


@dataclass(frozen=True)
class ExtractionContext:
    phase: str
    awaiting: str | None
    last_agent_message: str | None
    cleared: bool


class LLMClient(Protocol):
    name: str

    def extract(self, user_text: str, context: ExtractionContext) -> Extraction: ...

    def respond(self, plan: TurnPlan, history: list[dict], user_text: str) -> str: ...
