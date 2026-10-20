"""Identity normalization and matching for VERIFY_ID.

Rule: the caller is verified when 3 or more of {full name, DOB, phone, email,
SSN/national-ID last 4} match the *same* policyholder record. The policy number
only helps locate the record; it never counts toward the 3, but a policy number
that belongs to a different record blocks the match.

Nothing in this module tells the caller which field failed. `MatchResult`
deliberately carries no per-field detail.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

IDENTITY_FIELDS = ("full_name", "dob", "phone", "email", "id_last4")
REQUIRED_MATCHES = 3

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))


# ---------------------------------------------------------------- normalizers

def normalize_name(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = re.sub(r"[^a-z\s]", " ", value.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or None


def name_keys(value: str | None) -> set[str]:
    """Comparable forms of a name: as written, without spaces, and token-sorted.

    "Ya Wen Li", "Yawen Li" and "Li Ya Wen" therefore compare equal; a first
    name alone does not match a full name.
    """
    norm = normalize_name(value)
    if not norm:
        return set()
    tokens = norm.split()
    return {norm, norm.replace(" ", ""), " ".join(sorted(tokens))}


def _valid_date(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def normalize_dob(value: str | None) -> str | None:
    """Parse common DOB formats to YYYY-MM-DD. Slash dates are read as US
    month/day unless the first number cannot be a month."""
    if not value:
        return None
    text = value.strip().lower()
    text = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", text)

    m = re.search(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b", text)
    if m:
        return _valid_date(int(m[1]), int(m[2]), int(m[3]))

    m = re.search(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})\b", text)
    if m:
        first, second, year = int(m[1]), int(m[2]), int(m[3])
        if first > 12:
            return _valid_date(year, second, first)
        return _valid_date(year, first, second)

    m = re.search(rf"\b({_MONTH_RE})\.?\s+(\d{{1,2}}),?\s+(\d{{4}})\b", text)
    if m:
        return _valid_date(int(m[3]), _MONTHS[m[1]], int(m[2]))

    m = re.search(rf"\b(\d{{1,2}})\s+(?:of\s+)?({_MONTH_RE})\.?,?\s+(\d{{4}})\b", text)
    if m:
        return _valid_date(int(m[3]), _MONTHS[m[2]], int(m[1]))
    return None


def normalize_phone(value: str | None) -> str | None:
    """Reduce to the 10-digit US number; drops +1, dashes, spaces, parentheses."""
    if not value:
        return None
    digits = re.sub(r"\D", "", value)
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    return digits if len(digits) == 10 else None


def normalize_email(value: str | None) -> str | None:
    if not value:
        return None
    email = value.strip().strip(".,;").lower()
    return email if re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email) else None


def normalize_last4(value: str | None) -> str | None:
    if not value:
        return None
    digits = re.sub(r"\D", "", value)
    return digits[-4:] if len(digits) >= 4 else None


def normalize_policy(value: str | None) -> str | None:
    if not value:
        return None
    m = re.search(r"pol\W*(\d+)", value.lower())
    if m:
        return f"POL-{m[1]}"
    digits = re.sub(r"\D", "", value)
    return f"POL-{digits}" if digits else None


NORMALIZERS = {
    "full_name": lambda v: v.strip() if v and normalize_name(v) else None,
    "dob": normalize_dob,
    "phone": normalize_phone,
    "email": normalize_email,
    "id_last4": normalize_last4,
    "policy_number": normalize_policy,
}


def normalize_field(field: str, value: str | None) -> str | None:
    return NORMALIZERS[field](value)


# ------------------------------------------------------------------- matching

def _record_values(record: dict, field: str) -> set[str]:
    if field == "full_name":
        keys: set[str] = set()
        for name in [record.get("name")] + list(record.get("name_aliases", [])):
            keys |= name_keys(name)
        return keys
    if field == "dob":
        return {record["dob"]}
    if field == "phone":
        phones = [record.get("phone")] + list(record.get("phone_aliases", []))
        return {p for p in (normalize_phone(x) for x in phones) if p}
    if field == "email":
        emails = [record.get("email")] + list(record.get("email_aliases", []))
        return {e for e in (normalize_email(x) for x in emails) if e}
    if field == "id_last4":
        # ssn_last4 and national_id_last4 are the same identity slot.
        return {record["id_last4"]}
    raise KeyError(field)


def field_matches(field: str, value: str, record: dict) -> bool:
    if field == "full_name":
        return bool(name_keys(value) & _record_values(record, field))
    return normalize_field(field, value) in _record_values(record, field)


@dataclass(frozen=True)
class MatchResult:
    verified: bool
    party_id: str | None = None


def match_identity(provided: dict[str, str], policy_number: str | None,
                   policyholders: list[dict]) -> MatchResult:
    fields = {f: v for f, v in provided.items() if f in IDENTITY_FIELDS and v}
    if len(fields) < REQUIRED_MATCHES:
        return MatchResult(False)
    wanted_policy = normalize_policy(policy_number)
    hits = []
    for record in policyholders:
        matched = sum(1 for f, v in fields.items() if field_matches(f, v, record))
        if matched < REQUIRED_MATCHES:
            continue
        if wanted_policy and wanted_policy != record["policy_number"]:
            continue
        hits.append(record)
    if len(hits) == 1:
        return MatchResult(True, hits[0]["party_id"])
    return MatchResult(False)
