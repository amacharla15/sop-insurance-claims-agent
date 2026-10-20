"""Mock side effects: email outbox, human handoffs and callbacks, as JSON on disk.

Nothing here sends real email or contacts anyone.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RecordStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _write(self, kind: str, record: dict) -> dict:
        folder = self.root / kind
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / f"{record['id']}.json", "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2)
        return record

    def _list(self, kind: str) -> list[dict]:
        folder = self.root / kind
        if not folder.exists():
            return []
        records = []
        for path in folder.glob("*.json"):
            with open(path, encoding="utf-8") as fh:
                records.append(json.load(fh))
        return sorted(records, key=lambda r: r["created_at"], reverse=True)

    def send_email(self, session_id: str, preview: dict) -> dict:
        record = {"id": "EM-" + uuid.uuid4().hex[:6].upper(), "session_id": session_id,
                  "created_at": _now(), "mock": True, **preview}
        return self._write("outbox", record)

    def create_handoff(self, session_id: str, reason: str, context: dict) -> dict:
        record = {"id": "H-" + uuid.uuid4().hex[:6].upper(), "session_id": session_id,
                  "created_at": _now(), "reason": reason, "context": context}
        return self._write("handoffs", record)

    def create_callback(self, session_id: str, reason: str, context: dict) -> dict:
        record = {"id": "CB-" + uuid.uuid4().hex[:6].upper(), "session_id": session_id,
                  "created_at": _now(), "reason": reason, "context": context}
        return self._write("callbacks", record)

    def outbox(self) -> list[dict]:
        return self._list("outbox")

    def handoffs(self) -> list[dict]:
        return self._list("handoffs")


def build_email_preview(*, to_address: str, masked_to: str, first_name: str,
                        topics: list[str], claims: list[dict], followups: list[str]) -> dict:
    """Assemble the summary email from what the SOP engine tracked. No LLM."""
    case_ids = ", ".join(c["case_id"] for c in claims)
    subject = "Summary of your claims support conversation" + (f" ({case_ids})" if case_ids else "")
    lines = [f"Hello {first_name},", "",
             "Thank you for contacting claims support. Here is a summary of today's conversation.", "",
             "What we discussed:"]
    lines += [f"- {t}" for t in topics] or ["- General questions about your claims"]
    lines += ["", "Claim status:"]
    lines += [f"- {c['case_id']} ({c['case_type']}, filed {c['created_at']}): {c['status']}" for c in claims] \
        or ["- No specific claim was reviewed"]
    lines += ["", "Next steps and follow-up items:"]
    lines += [f"- {f}" for f in followups] or ["- No follow-up items"]
    lines += ["", "If you have more questions, contact claims support any time.", "",
              "Claims Support"]
    return {"to": to_address, "to_masked": masked_to, "subject": subject, "body": "\n".join(lines)}
