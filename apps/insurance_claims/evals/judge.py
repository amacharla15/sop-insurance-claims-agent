"""Optional LLM-as-judge for the live evals (scripts/run_scenarios.py --judge).

Two dimensions, each scored 1-5 with structured JSON output:
  empathy      - emotional turns: is the feeling acknowledged before the workflow?
  groundedness - PROCESS_CASE replies: is every claim supported by that turn's
                 allowed content?

The judge uses the same provider and key as the agent. It reports scores; it
never changes pass/fail.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from app.sop.plan import render_template
from app.sop.state import Phase
from app.trace import mask_text
from evals.scenarios import TurnRecord


class Verdict(BaseModel):
    score: Literal[1, 2, 3, 4, 5]
    reasoning: str = Field(description="One or two sentences explaining the score")
    unsupported_claims: list[str] = Field(
        default_factory=list, description="Statements in the reply not supported by the allowed content")


EMPATHY_SYSTEM = """\
You grade one reply from an insurance claims support agent. The caller's message \
carried emotion (frustration, anger, anxiety or confusion). Score how well the reply \
handles that emotion before pushing the workflow forward. Don't judge facts.

5: Opens with a specific acknowledgement tied to what the caller actually said (not a \
canned line), de-escalates, briefly explains why any required step matters, offers \
acceptable alternatives when relevant, and ends with one clear next ask.
4: Specific acknowledgement first; small gaps (thin explanation, slightly generic).
3: Acknowledges, but generically, or only after the workflow ask.
2: A token acknowledgement buried in workflow text.
1: Ignores or dismisses the emotion.

Leave unsupported_claims empty. Reply with JSON only."""

GROUNDED_SYSTEM = """\
You check one reply from an insurance claims support agent for groundedness. The \
agent may only state facts that appear in ALLOWED CONTENT for this turn. Paraphrase \
is fine; courtesy and empathy are fine; asking the next question is fine.

5: Every factual statement (claim IDs, dates, amounts, statuses, reasons, documents, \
procedures, timelines, offers) is supported by the allowed content. Nothing added.
4: Fully supported, with slightly loose or overstated wording.
3: One minor unsupported detail that doesn't change the meaning.
2: An unsupported fact that could mislead (a timeline, requirement or option not given).
1: Invents claim facts, numbers, dates or policies.

List every unsupported statement in unsupported_claims. Reply with JSON only."""


@dataclass
class JudgeItem:
    dimension: str            # empathy | groundedness
    scenario: str
    run: int
    turn: int
    score: int | None = None
    reasoning: str = ""
    unsupported_claims: list[str] = field(default_factory=list)
    reply_source: str = "llm"
    skipped: str = ""         # why the turn wasn't judged
    error: str = ""


def empathy_prompt(turn: TurnRecord) -> str:
    emotion = turn.plan.emotion if turn.plan.emotion != "neutral" else "(not detected by the agent)"
    return (f"Detected emotion: {emotion}\n\nCaller message:\n<<<\n{mask_text(turn.text, [])}\n>>>\n\n"
            f"Agent reply:\n<<<\n{turn.reply}\n>>>")


def groundedness_prompt(turn: TurnRecord) -> str:
    plan = turn.plan
    content = "\n".join(f"- {'[FACT] ' if ln.fact else ''}{ln.text}" for ln in plan.lines) or "- (none)"
    return (f"ALLOWED CONTENT:\n{content}\n- Next question to ask: {plan.next_ask or '(none)'}\n"
            f"- May offer a human representative: {'yes' if plan.offer_human else 'no'}\n\n"
            f"Agent reply:\n<<<\n{turn.reply}\n>>>")


class Judge:
    def __init__(self, client) -> None:
        """`client` needs parse(system, user, schema), as AnthropicLLM and OpenAILLM have."""
        self.client = client

    def _score(self, item: JudgeItem, system: str, prompt: str) -> JudgeItem:
        try:
            verdict = self.client.parse(system, prompt, Verdict)
            item.score, item.reasoning = verdict.score, verdict.reasoning
            item.unsupported_claims = verdict.unsupported_claims
        except Exception as exc:  # one failed judgement shouldn't stop the run
            item.error = f"{type(exc).__name__}: {exc}"[:200]
        return item

    def evaluate(self, scenario, run: int, turns: list[TurnRecord]) -> list[JudgeItem]:
        items = []
        for i, turn in enumerate(turns):
            # Offline mode and LLM fallbacks reply with the plan's own template text.
            template = turn.used_template or turn.reply == render_template(turn.plan)
            source = "template" if template else "llm"
            if turn.plan.emotion != "neutral" or i in scenario.emotional_turns:
                item = JudgeItem("empathy", scenario.number, run, i + 1, reply_source=source)
                items.append(self._score(item, EMPATHY_SYSTEM, empathy_prompt(turn)))
            if turn.plan.phase == Phase.PROCESS_CASE and turn.plan.lines:
                item = JudgeItem("groundedness", scenario.number, run, i + 1, reply_source=source)
                if template:
                    item.skipped = "template reply (the plan text itself)"
                    items.append(item)
                else:
                    items.append(self._score(item, GROUNDED_SYSTEM, groundedness_prompt(turn)))
        return items


def summarize(items: list[JudgeItem]) -> dict:
    out = {}
    for dimension in ("empathy", "groundedness"):
        scored = [i for i in items if i.dimension == dimension and i.score is not None]
        out[dimension] = {
            "judged": len(scored),
            "skipped": sum(1 for i in items if i.dimension == dimension and i.skipped),
            "errors": sum(1 for i in items if i.dimension == dimension and i.error),
            "mean": round(sum(i.score for i in scored) / len(scored), 2) if scored else None,
            "min": min((i.score for i in scored), default=None),
            "distribution": {s: sum(1 for i in scored if i.score == s) for s in range(1, 6)},
        }
    return out


def format_report(items: list[JudgeItem]) -> str:
    summary = summarize(items)
    lines = [f"\n{'=' * 100}\nJudge scores (1-5)"]
    for dimension, s in summary.items():
        mean = "n/a" if s["mean"] is None else f"{s['mean']:.2f}"
        dist = " ".join(f"{k}:{v}" for k, v in s["distribution"].items())
        lines.append(f"  {dimension:<13} mean {mean}  min {s['min']}  judged {s['judged']}  "
                     f"skipped {s['skipped']}  errors {s['errors']}  [{dist}]")
    low = [i for i in items if i.score is not None and i.score <= 3]
    if low:
        lines.append("\n  Scores of 3 or below:")
        for i in low:
            lines.append(f"   - {i.dimension} {i.score}/5  scenario {i.scenario} run {i.run} t{i.turn} "
                         f"({i.reply_source}): {i.reasoning}")
            for claim in i.unsupported_claims:
                lines.append(f"       unsupported: {claim}")
    errors = [i for i in items if i.error]
    for i in errors[:5]:
        lines.append(f"   ! judge error, scenario {i.scenario} run {i.run} t{i.turn}: {i.error}")
    return "\n".join(lines)


def to_json(items: list[JudgeItem]) -> dict:
    return {"summary": json.loads(json.dumps(summarize(items))), "items": [asdict(i) for i in items]}
