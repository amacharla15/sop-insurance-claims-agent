"""Phases, per-phase tool allowlists and the session state the SOP engine owns."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from app.sop.memory import Memory


class Phase(str, Enum):
    VERIFY_ID = "VERIFY_ID"
    RESOLVE_INTENT = "RESOLVE_INTENT"
    PROCESS_CASE = "PROCESS_CASE"
    POST_PROCESS = "POST_PROCESS"
    END = "END"
    TRANSFERRED = "TRANSFERRED"


TERMINAL_PHASES = {Phase.END, Phase.TRANSFERRED}

# Only these tools can run in each phase. The ToolRunner enforces this.
TOOLS_BY_PHASE: dict[Phase, set[str]] = {
    Phase.VERIFY_ID: {
        "verify_identity", "lookup_representative", "send_consent_request",
        "poll_consent", "create_callback", "create_handoff",
    },
    Phase.RESOLVE_INTENT: {"list_claims", "get_claim", "create_handoff"},
    Phase.PROCESS_CASE: {
        "get_claim", "list_claims", "get_document_guidance", "get_alternative_guidance",
        "get_followup_guidance", "explain_claim_fields", "create_handoff",
    },
    Phase.POST_PROCESS: {"build_email_preview", "send_email_summary", "create_handoff"},
    Phase.END: set(),
    Phase.TRANSFERRED: set(),
}

FIELD_LABELS = {
    "full_name": "full name",
    "dob": "date of birth",
    "phone": "phone number",
    "email": "email address",
    "id_last4": "last 4 digits of your SSN or national ID",
}


@dataclass
class VerificationState:
    verified: bool = False
    party_id: str | None = None
    verified_turn: int | None = None
    failed_attempts: int = 0
    last_signature: str | None = None
    refused_fields: set[str] = field(default_factory=set)
    full_refusals: int = 0


@dataclass
class ConsentState:
    scenario: str = "default"
    status: str = "not_needed"   # not_needed | pending | approved | denied | timed_out
    request_id: str | None = None
    polls: list[str] = field(default_factory=list)
    rep_on_file: bool | None = None


@dataclass
class EmailState:
    preview: dict | None = None
    outcome: str | None = None    # sent | skipped
    outbox_id: str | None = None


@dataclass
class SessionState:
    session_id: str
    phase: Phase = Phase.VERIFY_ID
    turn: int = 0
    memory: Memory = field(default_factory=Memory)
    verification: VerificationState = field(default_factory=VerificationState)
    consent: ConsentState = field(default_factory=ConsentState)
    email: EmailState = field(default_factory=EmailState)

    # What the agent is waiting for an answer to, e.g. "case_confirmation".
    awaiting: str | None = None
    active_case_id: str | None = None
    candidate_case_ids: list[str] = field(default_factory=list)
    hints_consumed_turn: int = 0
    pending_intents: list[str] = field(default_factory=list)

    off_topic_count: int = 0
    persuasion_count: int = 0
    angry_streak: int = 0
    emotion: str = "neutral"
    emotion_intensity: str = "low"

    topics_discussed: list[str] = field(default_factory=list)
    followups: list[str] = field(default_factory=list)
    cases_discussed: list[str] = field(default_factory=list)
    alternatives_offered: list[str] = field(default_factory=list)

    handoff: dict | None = None
    callback: dict | None = None
    guard_log: list[dict] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)

    @property
    def caller_role(self) -> str:
        return self.memory.get("caller_role") or "policyholder"

    @property
    def cleared(self) -> bool:
        """True once claim data may be used: identity verified and, for a
        representative, the policyholder's consent approved."""
        if not self.verification.verified:
            return False
        if self.caller_role == "representative":
            return self.consent.status == "approved"
        return True

    def note(self, item: str, bucket: list[str]) -> None:
        if item not in bucket:
            bucket.append(item)
