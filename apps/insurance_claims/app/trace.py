"""Per-session JSON trace: each turn's extraction, decision, tool calls and guard
result, with PII masked."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from app.llm.schemas import Extraction
from app.sop.state import SessionState

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE = re.compile(r"(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}")
_DATE = re.compile(
    r"\b\d{4}-\d{1,2}-\d{1,2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b|"
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b",
    re.I)
_POLICY = re.compile(r"\bPOL\W*\d+\b", re.I)
_DIGITS = re.compile(r"(?<![A-Za-z]-)\b\d{4}\b")


def mask_text(text: str, names: list[str]) -> str:
    if not text:
        return text
    out = _EMAIL.sub("<email>", text)
    out = _PHONE.sub("<phone>", out)
    out = _DATE.sub("<date>", out)
    out = _POLICY.sub("POL-****", out)
    out = _DIGITS.sub("<digits>", out)
    for name in sorted({n for n in names if n}, key=len, reverse=True):
        out = re.sub(re.escape(name), "<name>", out, flags=re.I)
    return out


def mask_extraction(ex: Extraction) -> dict:
    data = ex.model_dump()
    data["identity"] = {k: ("<provided>" if v else None) for k, v in data["identity"].items()}
    for key in ("representative_name", "alternate_email"):
        if data.get(key):
            data[key] = "<provided>"
    return data


class TraceLogger:
    def __init__(self, root: Path, known_names: list[str]) -> None:
        self.dir = Path(root) / "traces"
        self.known_names = known_names

    def path(self, session_id: str) -> Path:
        return self.dir / f"{session_id}.json"

    def log_turn(self, state: SessionState, *, user_text: str, extraction: Extraction, plan,
                 guard, reply: str, used_template: bool, llm_error: str | None) -> None:
        names = list(self.known_names)
        for slot in ("full_name", "representative_name"):
            value = state.memory.get(slot)
            if value:
                names += [value] + value.split()
        entry = {
            "turn": plan.turn,
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "phase_before": plan.phase_before.value,
            "phase_after": plan.phase.value,
            "user_text": mask_text(user_text, names),
            "extraction": mask_extraction(extraction),
            "decision": {
                "goal": plan.goal,
                "transitions": plan.transitions,
                "events": plan.events,
                "awaiting": state.awaiting,
                "verified": state.verification.verified,
                "cleared": state.cleared,
                "identity_field_types": sorted(state.memory.identity_values()),
                "failed_attempts": state.verification.failed_attempts,
                "off_topic_count": state.off_topic_count,
                "active_case_id": state.active_case_id,
            },
            "tool_calls": plan.tool_calls,
            "guard": {"blocked": guard.blocked, "triggers": guard.triggers},
            "reply": mask_text(reply, names),
            "used_template": used_template,
            "llm_error": llm_error,
        }
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.path(state.session_id)
        turns = json.loads(path.read_text()) if path.exists() else []
        turns.append(entry)
        path.write_text(json.dumps(turns, indent=2))
