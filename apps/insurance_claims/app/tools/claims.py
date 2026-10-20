"""Claim lookups over claims.json, plus the explicit document alias table."""

from __future__ import annotations

import re
from datetime import date

from app.tools.data import Fixtures

# claims.json names documents differently from the guideline keys. The mapping
# is explicit so the LLM never has to guess. None = no specific guideline entry.
DOCUMENT_ALIASES: dict[str, str | None] = {
    "pathology report": "original pathology report",
    "original pathology report": "original pathology report",
    "office note": "treating provider office note",
    "treating provider office note": "treating provider office note",
    "diagnosis report": None,
    "repair estimate": "repair estimate",
    "accident photos": "supplemental accident scene photos",
    "supplemental accident scene photos": "supplemental accident scene photos",
}

# Phrases a caller might use for a document, mapped to the claims.json name.
DOCUMENT_MENTIONS: dict[str, str] = {
    "pathology": "pathology report",
    "path report": "pathology report",
    "lab report": "pathology report",
    "office note": "office note",
    "office visit note": "office note",
    "visit note": "office note",
    "clinic note": "office note",
    "provider note": "office note",
    "doctor's note": "office note",
    "doctors note": "office note",
    "diagnosis": "diagnosis report",
    "repair estimate": "repair estimate",
    "estimate": "repair estimate",
    "scene photo": "accident photos",
    "accident photo": "accident photos",
    "photos": "accident photos",
}

_MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July",
                "August", "September", "October", "November", "December"]


def list_claims(fixtures: Fixtures, party_id: str) -> list[dict]:
    return [c for c in fixtures.claims if c["party_id"] == party_id]


def get_claim(fixtures: Fixtures, case_id: str) -> dict | None:
    return next((c for c in fixtures.claims if c["case_id"] == case_id), None)


def filter_claims(claims: list[dict], hints: dict) -> list[dict]:
    """Filter by claim_id, case_type, status, month and year hints."""
    out = []
    for c in claims:
        created = date.fromisoformat(c["created_at"])
        if hints.get("claim_id") and c["case_id"] != hints["claim_id"]:
            continue
        if hints.get("case_type") and c["case_type"] != hints["case_type"]:
            continue
        if hints.get("status") and c["status"] != hints["status"]:
            continue
        if hints.get("month") and created.month != hints["month"]:
            continue
        if hints.get("year") and created.year != hints["year"]:
            continue
        out.append(c)
    return out


def format_date(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{_MONTH_NAMES[d.month - 1]} {d.day}, {d.year}"


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def claim_summary_line(claim: dict) -> str:
    """Summary-level description: type, date, status. No reasons or amounts."""
    kind = claim["case_type"]
    return f"{_article(kind)} {kind} claim from {format_date(claim['created_at'])} ({claim['status']})"


STATUS_PHRASES = {"denied": "that was denied", "closed": "that is closed", "open": "that is still open"}


def claim_confirm_line(claim: dict) -> str:
    """e.g. "a healthcare claim from January 12, 2026 that was denied"."""
    kind = claim["case_type"]
    status = STATUS_PHRASES.get(claim["status"], f"with status {claim['status']}")
    return f"{_article(kind)} {kind} claim from {format_date(claim['created_at'])} {status}"


def describe_hints(hints: dict) -> str:
    parts = ["a"]
    if hints.get("status"):
        parts.append(hints["status"])
    parts.append(hints.get("case_type") or "")
    parts.append("claim")
    if hints.get("month"):
        parts.append(f"from {_MONTH_NAMES[hints['month'] - 1]}")
        if hints.get("year"):
            parts.append(str(hints["year"]))
    elif hints.get("year"):
        parts.append(f"from {hints['year']}")
    if hints.get("claim_id"):
        parts = [f"claim {hints['claim_id']}"]
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def canonical_document(name: str) -> str | None:
    return DOCUMENT_ALIASES.get(name.strip().lower())


def resolve_document_mention(text: str | None, claim: dict) -> str | None:
    """Map caller wording to one of the claim's documents_needed entries."""
    if not text:
        return None
    lowered = text.lower()
    needed = claim.get("documents_needed", [])
    for doc in needed:
        if doc in lowered:
            return doc
    for phrase, doc in DOCUMENT_MENTIONS.items():
        if phrase in lowered and doc in needed:
            return doc
    return None


def join_documents(docs: list[str]) -> str:
    if not docs:
        return ""
    if len(docs) == 1:
        return f"the {docs[0]}"
    return "the " + ", the ".join(docs[:-1]) + f" and the {docs[-1]}"
