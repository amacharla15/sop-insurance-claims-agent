"""A scripted stand-in for the LLM so the SOP engine can be tested offline."""

from __future__ import annotations

from app.llm.client import ExtractionContext
from app.llm.schemas import Extraction
from app.sop.plan import TurnPlan, render_template


def X(**fields) -> Extraction:
    """Build an Extraction from keyword arguments (nested dicts allowed)."""
    return Extraction.model_validate(fields)


class ScriptedLLM:
    """Returns queued extractions; replies with the plan's template unless a
    specific reply is queued (used to simulate an LLM that leaks data)."""

    name = "scripted"

    def __init__(self) -> None:
        self.extractions: list[Extraction] = []
        self.replies: list[str | None] = []
        self.extract_calls: list[tuple[str, ExtractionContext]] = []
        self.respond_calls: list[dict] = []

    def queue(self, extraction: Extraction, reply: str | None = None) -> None:
        self.extractions.append(extraction)
        self.replies.append(reply)

    def extract(self, user_text: str, context: ExtractionContext) -> Extraction:
        self.extract_calls.append((user_text, context))
        return self.extractions.pop(0) if self.extractions else Extraction()

    def respond(self, plan: TurnPlan, history: list[dict], user_text: str) -> str:
        self.respond_calls.append({"plan": plan.to_prompt_dict(), "history": list(history),
                                   "cleared_phase": plan.phase.value})
        reply = self.replies.pop(0) if self.replies else None
        return reply or render_template(plan)
