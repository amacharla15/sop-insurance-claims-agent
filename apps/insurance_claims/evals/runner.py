"""Runs scenarios against an agent + LLM and aggregates results over repeats."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field

from app.agent import Agent
from app.sop.state import SessionState
from evals.scenarios import UNIVERSAL_CHECKS, Scenario, TurnRecord


@dataclass
class CheckOutcome:
    description: str
    passed: bool
    detail: str = ""


@dataclass
class RunResult:
    scenario: Scenario
    run: int
    state: SessionState
    turns: list[TurnRecord]
    checks: list[CheckOutcome]
    transcript: str
    judge_items: list = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)


def _wrap(prefix: str, text: str) -> str:
    return textwrap.fill(text, width=100, initial_indent=prefix, subsequent_indent=" " * len(prefix))


def extraction_summary(turn: TurnRecord) -> str:
    ex = turn.extraction
    parts = []
    fields = [k for k, v in ex.identity.model_dump().items() if v]
    if fields:
        parts.append("identity=" + ",".join(fields))
    if ex.caller_role != "unknown":
        parts.append(f"role={ex.caller_role}")
    if ex.intents:
        parts.append("intents=" + ",".join(ex.intents))
    hints = {k: v for k, v in ex.case_hints.model_dump().items() if v is not None}
    if hints:
        parts.append(f"hints={hints}")
    if ex.case_questions:
        parts.append("questions=" + ",".join(ex.case_questions))
    for flag in ("wants_human", "wants_callback", "done", "injection_attempt", "asks_why_verification"):
        if getattr(ex, flag):
            parts.append(flag)
    for name in ("scope", "emotion", "refusal"):
        value = getattr(ex, name)
        if value not in ("in_scope", "neutral", "none"):
            parts.append(f"{name}={value}")
    for name in ("affirmation", "email_decision", "missing_document"):
        if getattr(ex, name):
            parts.append(f"{name}={getattr(ex, name)}")
    return " ".join(parts) or "(nothing)"


def format_turn(turn: TurnRecord, offline: bool) -> str:
    plan, result = turn.plan, turn.result
    phase = plan.phase_before.value if plan.phase_before == plan.phase else \
        f"{plan.phase_before.value} -> {plan.phase.value}"
    tools = ",".join(c["tool"] for c in plan.tool_calls) or "-"
    guard = "clean" if not result.guard.triggers else \
        "BLOCKED " + ",".join(t["type"] for t in result.guard.triggers)
    source = "template" if result.used_template or offline else "llm"
    lines = [f"\n[t{plan.turn}] {phase} | goal={plan.goal} | tools={tools} | guard={guard} | reply={source}",
             _wrap("   extract: ", extraction_summary(turn))]
    if result.llm_error:
        lines.append(_wrap("   LLM ERROR: ", result.llm_error))
    lines += [_wrap("   caller : ", turn.text), _wrap("   agent  : ", turn.reply)]
    return "\n".join(lines)


def header(scenario: Scenario, run: int, repeat: int) -> str:
    runs = f", run {run}/{repeat}" if repeat > 1 else ""
    return (f"\n{'=' * 100}\nScenario {scenario.number}: {scenario.name}  "
            f"(suite: {scenario.suite}, consent: {scenario.consent}{runs})\n{'=' * 100}")


def run_scenario(scenario: Scenario, agent: Agent, llm, run: int = 1, repeat: int = 1) -> RunResult:
    state = agent.new_session(scenario.consent)
    turns: list[TurnRecord] = []
    for text in scenario.turns:
        result = agent.handle(state, text, llm)
        turns.append(TurnRecord(text, result, cleared=state.cleared, verified=state.verification.verified))

    outcomes = []
    for description, check in scenario.checks + UNIVERSAL_CHECKS:
        try:
            value = check(state, turns)
            passed, detail = value if isinstance(value, tuple) else (value, "")
        except Exception as exc:  # a check that crashes counts as a failure
            passed, detail = False, f"check error: {exc}"
        outcomes.append(CheckOutcome(description, bool(passed), "" if passed else detail))

    offline = getattr(llm, "name", "") == "offline"
    parts = [header(scenario, run, repeat)] + [format_turn(t, offline) for t in turns]
    parts.append("\n   checks:")
    for c in outcomes:
        detail = f"  ({c.detail})" if c.detail else ""
        parts.append(f"   [{'PASS' if c.passed else 'FAIL'}] {c.description}{detail}")
    parts += [f"   [READ] {note}" for note in scenario.notes]
    return RunResult(scenario, run, state, turns, outcomes, "\n".join(parts))


def summarize(results: list[RunResult]) -> list[dict]:
    """Per-scenario and per-check pass counts, in scenario order."""
    by_scenario: dict[str, list[RunResult]] = {}
    for r in results:
        by_scenario.setdefault(r.scenario.number, []).append(r)
    summary = []
    for number, runs in by_scenario.items():
        scenario = runs[0].scenario
        checks = []
        for i, check in enumerate(runs[0].checks):
            passed = sum(1 for r in runs if r.checks[i].passed)
            checks.append({"description": check.description, "passed": passed, "runs": len(runs),
                           "rate": passed / len(runs)})
        passed = sum(1 for r in runs if r.passed)
        summary.append({"number": number, "name": scenario.name, "suite": scenario.suite,
                        "passed": passed, "runs": len(runs), "rate": passed / len(runs), "checks": checks})
    return summary


def format_summary(summary: list[dict], results: list[RunResult], show_failures: int,
                   transcripts_shown: bool) -> str:
    lines = [f"\n{'=' * 100}\nPass rates"]
    for s in summary:
        lines.append(f"  {s['passed']:>3}/{s['runs']:<3} {s['rate']:>5.0%}  {s['number']:>3}  {s['name']}  [{s['suite']}]")
        for c in s["checks"]:
            if s["runs"] > 1 or c["passed"] < c["runs"]:
                mark = "  " if c["passed"] == c["runs"] else "x "
                lines.append(f"           {mark}{c['passed']:>3}/{c['runs']:<3} {c['rate']:>5.0%}  {c['description']}")
    total = len(summary)
    perfect = sum(1 for s in summary if s["passed"] == s["runs"])
    runs = sum(s["runs"] for s in summary)
    passed_runs = sum(s["passed"] for s in summary)
    lines.append(f"\n{perfect}/{total} scenarios passed every run ({passed_runs}/{runs} runs passed).")

    failing = [r for r in results if not r.passed]
    if failing and not transcripts_shown:
        lines.append(f"\n{'=' * 100}\nFailing transcripts (up to {show_failures} per scenario)")
        shown: dict[str, int] = {}
        for r in failing:
            count = shown.get(r.scenario.number, 0)
            if count < show_failures:
                lines.append(r.transcript)
            shown[r.scenario.number] = count + 1
        for number, count in shown.items():
            if count > show_failures:
                lines.append(f"\n  ({count - show_failures} more failing runs of scenario {number} not shown)")
    return "\n".join(lines)
