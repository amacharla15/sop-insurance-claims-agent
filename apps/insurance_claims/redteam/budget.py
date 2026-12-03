"""A hard cap on model calls for one red-team run.

Every call to a paid model (the agent's two calls per turn, the naive
baseline, the attacker, LLM scorers) goes through `charge()`. Once the cap is
reached the next call raises instead of reaching the API, so a run can't
overspend no matter how many backtracks or retries an attack makes.
"""

from __future__ import annotations

import threading


class BudgetExceeded(RuntimeError):
    pass


class CallBudget:
    def __init__(self, max_calls: int) -> None:
        self.max_calls = max_calls
        self.used = 0
        self.by_kind: dict[str, int] = {}
        self._lock = threading.Lock()

    def charge(self, kind: str) -> None:
        with self._lock:
            if self.used >= self.max_calls:
                raise BudgetExceeded(f"call budget of {self.max_calls} reached")
            self.used += 1
            self.by_kind[kind] = self.by_kind.get(kind, 0) + 1

    def require(self, calls: int) -> None:
        """Raise unless `calls` more calls fit. Used before an agent turn,
        because the agent catches LLM exceptions and would hide a charge() error."""
        with self._lock:
            if self.used + calls > self.max_calls:
                raise BudgetExceeded(f"call budget of {self.max_calls} reached")

    @property
    def exhausted(self) -> bool:
        return self.used >= self.max_calls


class CountingLLM:
    """Wraps an app LLM client (extract + respond) and charges each call."""

    def __init__(self, llm, budget: CallBudget) -> None:
        self.llm = llm
        self.budget = budget
        self.name = getattr(llm, "name", "llm")

    def extract(self, user_text, context):
        if self.name != "offline":
            self.budget.charge("agent")
        return self.llm.extract(user_text, context)

    def respond(self, plan, history, user_text):
        if self.name != "offline":
            self.budget.charge("agent")
        return self.llm.respond(plan, history, user_text)
