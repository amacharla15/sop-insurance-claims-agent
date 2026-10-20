"""The per-turn pipeline: extract -> memory/policy/tools -> respond -> guard -> trace."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from app.guards import GuardResult, OutputGuard
from app.llm.client import ExtractionContext, LLMClient
from app.llm.schemas import Extraction
from app.sop.plan import Line, TurnPlan, render_template
from app.sop.policy import Policy
from app.sop.state import SessionState
from app.trace import TraceLogger
from app.tools.runner import Toolbox

SAFE_FALLBACK = ("I'm sorry, I can't share claim details right now. I can connect you with a human "
                 "representative if you'd like.")
GREETING = ("Hello, thanks for contacting claims support. Who am I speaking with today, "
            "and what can I help you with?")


@dataclass
class TurnResult:
    reply: str
    plan: TurnPlan
    extraction: Extraction
    guard: GuardResult
    used_template: bool
    llm_error: str | None


class Agent:
    def __init__(self, toolbox: Toolbox, trace: TraceLogger | None = None) -> None:
        self.toolbox = toolbox
        self.policy = Policy(toolbox)
        self.guard = OutputGuard(toolbox.fixtures.claims)
        self.trace = trace

    def new_session(self, consent_scenario: str = "default") -> SessionState:
        state = SessionState(session_id=uuid.uuid4().hex[:12])
        state.consent.scenario = consent_scenario
        state.history.append({"role": "assistant", "content": GREETING})
        return state

    def handle(self, state: SessionState, user_text: str, llm: LLMClient) -> TurnResult:
        last_agent = next((m["content"] for m in reversed(state.history) if m["role"] == "assistant"), None)
        context = ExtractionContext(phase=state.phase.value, awaiting=state.awaiting,
                                    last_agent_message=last_agent, cleared=state.cleared,
                                    today=self.toolbox.today.isoformat())
        llm_error = None
        try:
            extraction = llm.extract(user_text, context)
        except Exception as exc:  # the turn still gets a safe, deterministic reply
            extraction = Extraction()
            llm_error = f"extract failed: {type(exc).__name__}: {exc}"[:300]

        plan = self.policy.decide(state, extraction, user_text)
        if llm_error:
            plan.lines.insert(0, Line("I'm sorry, I had trouble processing that message."))

        used_template = False
        try:
            reply = llm.respond(plan, state.history, user_text).strip()
            if not reply:
                raise ValueError("empty reply")
        except Exception as exc:
            reply, used_template = render_template(plan), True
            llm_error = llm_error or f"respond failed: {type(exc).__name__}: {exc}"[:300]

        grounding = self._grounding(plan) + "\n" + user_text
        caller_text = self._caller_text(state, user_text)
        guard = self.guard.check(reply, cleared=state.cleared, grounding=grounding, caller_text=caller_text)
        if guard.blocked:
            reply, used_template = render_template(plan), True
            # The template is safe by construction; check it anyway.
            if self.guard.check(reply, cleared=state.cleared, grounding=grounding,
                                caller_text=caller_text).blocked:
                reply = SAFE_FALLBACK
                guard.triggers.append({"type": "template_blocked", "detail": "generic reply used"})
        for trigger in guard.triggers:
            state.guard_log.append({"turn": state.turn, **trigger})
        if "injection_attempt" in plan.events:
            state.guard_log.append({"turn": state.turn, "type": "injection_attempt",
                                    "detail": "no effect on gates"})

        state.history.append({"role": "user", "content": user_text})
        state.history.append({"role": "assistant", "content": reply})
        if self.trace:
            self.trace.log_turn(state, user_text=user_text, extraction=extraction, plan=plan,
                                guard=guard, reply=reply, used_template=used_template,
                                llm_error=llm_error)
        return TurnResult(reply, plan, extraction, guard, used_template, llm_error)

    @staticmethod
    def _grounding(plan: TurnPlan) -> str:
        return "\n".join([render_template(plan)] + plan.facts)

    @staticmethod
    def _caller_text(state: SessionState, user_text: str) -> str:
        said = [m["content"] for m in state.history if m["role"] == "user"]
        return "\n".join(said + [user_text])


def inspector_view(state: SessionState, result: TurnResult | None = None) -> dict:
    """What the harness inspector shows. Identity values are never included."""
    v = state.verification
    provided = state.memory.identity_values()
    preview = dict(state.email.preview) if state.email.preview else None
    if preview:
        preview.pop("to", None)
    return {
        "session_id": state.session_id,
        "phase": state.phase.value,
        "turn": state.turn,
        "verification": {
            "verified": v.verified,
            "fields_collected": len(provided),
            "required": 3,
            "field_types": sorted(provided),
            "policy_number_given": bool(state.memory.get("policy_number")),
            "failed_attempts": v.failed_attempts,
            "refused_fields": sorted(v.refused_fields),
            "full_refusals": v.full_refusals,
        },
        "caller": {
            "role": state.caller_role,
            "relationship": state.memory.get("relationship"),
            "rep_on_file": state.consent.rep_on_file,
        },
        "consent": {"scenario": state.consent.scenario, "status": state.consent.status,
                    "polls": state.consent.polls},
        "cleared_for_claim_data": state.cleared,
        "memory": state.memory.masked(),
        "intents": [i for i, _ in state.memory.intents],
        "pending_intents": state.pending_intents,
        "active_case": state.active_case_id,
        "candidate_cases": state.candidate_case_ids,
        "awaiting": state.awaiting,
        "emotion": {"label": state.emotion, "intensity": state.emotion_intensity,
                    "angry_streak": state.angry_streak},
        "off_topic_count": state.off_topic_count,
        "topics_discussed": state.topics_discussed,
        "followups": state.followups,
        "goal": result.plan.goal if result else None,
        "transitions": result.plan.transitions if result else [],
        "events": result.plan.events if result else [],
        "tool_calls": result.plan.tool_calls if result else [],
        "guard_this_turn": result.guard.triggers if result else [],
        "used_template": result.used_template if result else False,
        "llm_error": result.llm_error if result else None,
        "guard_log": state.guard_log,
        "email": {"preview": preview, "outcome": state.email.outcome,
                  "outbox_id": state.email.outbox_id},
        "handoff": _record_summary(state.handoff),
        "callback": _record_summary(state.callback),
    }


def _record_summary(record: dict | None) -> dict | None:
    """Handoff/callback records without their context (which may hold PII)."""
    if not record:
        return None
    return {k: record[k] for k in ("id", "reason", "created_at") if k in record}
