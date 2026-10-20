"""Session memory: everything the caller has said, kept regardless of phase.

Each slot records the turn it came from. A later value for the same slot is a
correction and overwrites the earlier one (the old value is kept in history).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.llm.schemas import Extraction
from app.sop.verification import IDENTITY_FIELDS, normalize_field

CASE_HINT_SLOTS = ("claim_id", "case_type", "status", "month", "year")


@dataclass
class Slot:
    value: Any
    turn: int
    history: list[tuple[Any, int]] = field(default_factory=list)


class Memory:
    def __init__(self) -> None:
        self.slots: dict[str, Slot] = {}
        self.intents: list[tuple[str, int]] = []

    # ------------------------------------------------------------ primitives
    def remember(self, name: str, value: Any, turn: int) -> bool:
        """Store a value. Returns True if this added or changed the slot."""
        if value is None or value == "":
            return False
        slot = self.slots.get(name)
        if slot is None:
            self.slots[name] = Slot(value, turn)
            return True
        if slot.value == value:
            return False
        slot.history.append((slot.value, slot.turn))
        slot.value, slot.turn = value, turn
        return True

    def get(self, name: str) -> Any:
        slot = self.slots.get(name)
        return slot.value if slot else None

    def turn_of(self, name: str) -> int | None:
        slot = self.slots.get(name)
        return slot.turn if slot else None

    def forget(self, *names: str) -> None:
        for name in names:
            self.slots.pop(name, None)

    # ------------------------------------------------------------ extraction
    def merge(self, ex: Extraction, turn: int) -> list[str]:
        """Merge one turn's extraction. Returns the names of changed slots."""
        changed: list[str] = []

        def put(name: str, value: Any) -> None:
            if self.remember(name, value, turn):
                changed.append(name)

        for f in IDENTITY_FIELDS + ("policy_number",):
            raw = getattr(ex.identity, f)
            # Store the normalized value when it parses so "03/15/1985" and
            # "1985-03-15" are not treated as a correction of each other.
            put(f, normalize_field(f, raw) or (raw.strip() if raw else None))

        if ex.caller_role != "unknown":
            put("caller_role", ex.caller_role)
        put("representative_name", ex.representative_name)
        put("relationship", ex.relationship_to_policyholder)

        for slot in CASE_HINT_SLOTS:
            value = getattr(ex.case_hints, slot)
            if slot == "claim_id" and value:
                value = value.strip().upper().replace(" ", "")
            put(slot, value)

        put("missing_document", ex.missing_document)
        put("alternate_email", ex.alternate_email)

        known = {i for i, _ in self.intents}
        for intent in ex.intents:
            if intent not in known:
                self.intents.append((intent, turn))
                known.add(intent)
                changed.append(f"intent:{intent}")
        return changed

    # --------------------------------------------------------------- queries
    def identity_values(self) -> dict[str, str]:
        """The verification fields collected so far (policy number excluded)."""
        return {f: self.get(f) for f in IDENTITY_FIELDS if self.get(f)}

    def case_hints(self) -> dict[str, Any]:
        return {s: self.get(s) for s in CASE_HINT_SLOTS if self.get(s) is not None}

    def masked(self) -> dict[str, dict]:
        """Slots for display: values masked, with the turn they came from."""
        out = {}
        for name, slot in self.slots.items():
            out[name] = {"value": mask_value(name, slot.value), "turn": slot.turn,
                         "corrections": len(slot.history)}
        if self.intents:
            out["intents"] = {"value": [i for i, _ in self.intents],
                              "turn": self.intents[0][1], "corrections": 0}
        return out


def mask_email(email: str) -> str:
    local, _, domain = email.partition("@")
    return f"{local[:1]}*****@{domain}" if domain else "*****"


def mask_value(name: str, value: Any) -> Any:
    if value is None:
        return None
    text = str(value)
    if name == "full_name" or name == "representative_name":
        return " ".join(part[:1] + "." for part in text.split())
    if name == "dob":
        return "****-**-**"
    if name == "phone":
        return "***-***-" + text[-4:]
    if name in ("email", "alternate_email"):
        return mask_email(text)
    if name == "id_last4":
        return "**" + text[-2:]
    if name == "policy_number":
        return "POL-**" + text[-2:]
    return value
