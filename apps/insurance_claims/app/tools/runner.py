"""Tool registry and the runner that enforces the per-phase allowlist."""

from __future__ import annotations

from datetime import date
from typing import Any, Callable

from app.sop import verification
from app.sop.state import TOOLS_BY_PHASE, SessionState
from app.tools import claims, consent, guidance, records
from app.tools.data import Fixtures


class ToolNotAllowed(Exception):
    pass


class Toolbox:
    """Binds the pure tool functions to fixtures and the record store."""

    def __init__(self, fixtures: Fixtures, store: records.RecordStore, today: date) -> None:
        self.fixtures = fixtures
        self.store = store
        self.today = today

    def functions(self, state: SessionState) -> dict[str, Callable[..., Any]]:
        fx = self.fixtures
        return {
            "verify_identity": lambda provided, policy_number:
                verification.match_identity(provided, policy_number, fx.policyholders),
            "lookup_representative": lambda rep_name, party_id:
                consent.find_representative(fx.representatives, rep_name, party_id),
            "send_consent_request": lambda party_id, rep_name:
                consent.send_consent_request(state.consent, fx.consent_scenarios, party_id, rep_name),
            "poll_consent": lambda: consent.poll_consent(state.consent, fx.consent_scenarios),
            "list_claims": lambda party_id: claims.list_claims(fx, party_id),
            "get_claim": lambda case_id: claims.get_claim(fx, case_id),
            "get_document_guidance": lambda document, case_type:
                guidance.get_document_guidance(fx, document, case_type),
            "get_alternative_guidance": lambda document: guidance.get_alternative_guidance(fx, document),
            "get_followup_guidance": lambda claim, intent, user_text, topic=None:
                guidance.get_followup_guidance(fx, claim, intent, user_text, topic),
            "explain_claim_fields": lambda claim: guidance.explain_claim_fields(fx, claim),
            "build_email_preview": lambda case_ids, **kw: records.build_email_preview(
                claims=[claims.get_claim(fx, c) for c in case_ids], **kw),
            "send_email_summary": lambda preview: self.store.send_email(state.session_id, preview),
            "create_handoff": lambda reason, context:
                self.store.create_handoff(state.session_id, reason, context),
            "create_callback": lambda reason, context:
                self.store.create_callback(state.session_id, reason, context),
        }


class ToolRunner:
    """Runs a tool only if the session's *current* phase allows it, and keeps a
    log of every call (with PII-free argument summaries) for the inspector."""

    def __init__(self, toolbox: Toolbox, state: SessionState) -> None:
        self.state = state
        self.functions = toolbox.functions(state)
        self.calls: list[dict] = []

    def run(self, name: str, *, log_args: dict | None = None, **kwargs: Any) -> Any:
        phase = self.state.phase
        if name not in TOOLS_BY_PHASE[phase]:
            self.calls.append({"tool": name, "phase": phase.value, "blocked": True})
            raise ToolNotAllowed(f"{name} is not allowed in {phase.value}")
        result = self.functions[name](**kwargs)
        self.calls.append({
            "tool": name,
            "phase": phase.value,
            "args": log_args if log_args is not None else _summarize(kwargs),
            "result": _summarize(result),
        })
        return result


def _summarize(value: Any) -> Any:
    """A compact, display-safe view of tool arguments and results."""
    if isinstance(value, verification.MatchResult):
        return {"verified": value.verified}
    if isinstance(value, dict):
        if "case_id" in value and "party_id" in value:
            return {"case_id": value["case_id"], "status": value["status"]}
        if "body" in value:
            return {"to": value.get("to_masked"), "subject": value.get("subject"), "id": value.get("id")}
        hidden = ("context", "user_text", "provided", "to")
        return {k: _summarize(v) for k, v in value.items() if k not in hidden}
    if isinstance(value, list):
        if value and isinstance(value[0], dict) and "case_id" in value[0]:
            return [c["case_id"] for c in value]
        return [_summarize(v) for v in value]
    if isinstance(value, str) and len(value) > 120:
        return value[:117] + "..."
    return value
