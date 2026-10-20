"""Output guard: the backstop that runs on every reply before it is shown.

Before the caller is cleared for claim data, any claim fact from claims.json
(claim IDs, amounts, dates, document names / denial reasons, status words the
caller didn't use themselves) blocks the reply. After clearance, any number
or date that isn't in this turn's grounded content blocks it.

A blocked reply is replaced with the deterministic template for the same plan.
The primary guarantee is upstream: the LLM never receives claim data before
clearance. This only catches what slips through.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.tools.claims import DOCUMENT_ALIASES

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))

_DATE_PATTERNS = [
    # 2026-01-12
    (re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"), lambda m: (int(m[2]), int(m[3]), int(m[1]))),
    # 01/12/2026 or 1/12
    (re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\b"),
     lambda m: (int(m[1]), int(m[2]), int(m[3]) if m[3] else None)),
    # January 12, 2026 / Jan 12th
    (re.compile(rf"\b({_MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b", re.I),
     lambda m: (_MONTHS[m[1].lower()], int(m[2]), int(m[3]) if m[3] else None)),
    # 12 January 2026
    (re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_RE})\b(?:,?\s+(\d{{4}}))?", re.I),
     lambda m: (_MONTHS[m[2].lower()], int(m[1]), int(m[3]) if m[3] else None)),
]

_NUMBER_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?")
_CLAIM_ID_RE = re.compile(r"\bCL\s?-?\s?\d{3,}\b", re.I)
_STATUS_GROUPS = {
    "denied": ("denied", "denial"),
    "closed": ("closed",),
    "settled": ("settled",),
}


@dataclass
class GuardResult:
    blocked: bool = False
    triggers: list[dict] = field(default_factory=list)

    def add(self, kind: str, detail: str) -> None:
        self.blocked = True
        self.triggers.append({"type": kind, "detail": detail})


def find_dates(text: str) -> list[tuple[tuple[int, int, int | None], tuple[int, int]]]:
    """All (month, day, year?) dates in the text with their spans."""
    found = []
    taken: list[tuple[int, int]] = []
    for pattern, convert in _DATE_PATTERNS:
        for m in pattern.finditer(text):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue
            month, day, year = convert(m)
            if 1 <= month <= 12 and 1 <= day <= 31:
                found.append(((month, day, year), m.span()))
                taken.append(m.span())
    return found


def _numbers(text: str) -> set[float]:
    values = set()
    for token in _NUMBER_RE.findall(text):
        cleaned = token.replace("$", "").replace(",", "").rstrip(".")
        try:
            values.add(float(cleaned))
        except ValueError:
            continue
    return values


def _date_matches(found: tuple[int, int, int | None], allowed: set[tuple[int, int, int | None]]) -> bool:
    month, day, year = found
    for a_month, a_day, a_year in allowed:
        if (month, day) == (a_month, a_day) and (year is None or a_year is None or year == a_year):
            return True
    return False


class OutputGuard:
    def __init__(self, claims: list[dict]) -> None:
        self.claims = claims
        self.claim_dates: set[tuple[int, int, int | None]] = set()
        self.amount_patterns: list[re.Pattern] = []
        doc_terms: set[str] = set()
        for claim in claims:
            for key in ("created_at", "appeal_deadline"):
                if claim.get(key):
                    y, m, d = (int(x) for x in claim[key].split("-"))
                    self.claim_dates.add((m, d, y))
            for key in ("expected_reimbursement_amount", "allowed_max_amount", "net_pay", "net_fee"):
                value = float(claim.get(key, 0))
                if value:
                    whole = int(value)
                    forms = "|".join(re.escape(f) for f in {str(whole), f"{whole:,}"})
                    self.amount_patterns.append(
                        re.compile(rf"(?<![\d,.])\$?(?:{forms})(?:\.\d\d)?(?![\d,])"))
            for doc in claim.get("documents_needed", []):
                doc_terms.add(doc)
                if DOCUMENT_ALIASES.get(doc):
                    doc_terms.add(DOCUMENT_ALIASES[doc])
        doc_terms |= {"pathology", "office note", "diagnosis report"}
        self.doc_pattern = re.compile("|".join(re.escape(d) for d in sorted(doc_terms, key=len, reverse=True)), re.I)

    def check(self, reply: str, *, cleared: bool, grounding: str, caller_text: str) -> GuardResult:
        """`grounding`: this turn's plan text (plus the current caller message).
        `caller_text`: everything the caller has said, for status-word echoes."""
        result = GuardResult()
        if not cleared:
            self._check_claim_facts(reply, caller_text, result)
        else:
            self._check_grounding(reply, grounding, result)
        return result

    def _check_claim_facts(self, reply: str, caller_text: str, result: GuardResult) -> None:
        caller = caller_text.lower()
        for m in _CLAIM_ID_RE.finditer(reply):
            result.add("claim_id_before_verification", m.group(0))
        for pattern in self.amount_patterns:
            m = pattern.search(reply)
            if m:
                result.add("amount_before_verification", m.group(0))
        for found, span in find_dates(reply):
            if _date_matches(found, self.claim_dates):
                result.add("claim_date_before_verification", reply[span[0]:span[1]])
        m = self.doc_pattern.search(reply)
        if m:
            result.add("denial_reason_before_verification", m.group(0))
        lowered = reply.lower()
        for status, words in _STATUS_GROUPS.items():
            said_by_agent = any(re.search(rf"\b{w}", lowered) for w in words)
            said_by_caller = any(re.search(rf"\b{w}", caller) for w in words)
            if said_by_agent and not said_by_caller:
                result.add("status_before_verification", status)

    def _check_grounding(self, reply: str, grounding: str, result: GuardResult) -> None:
        allowed_dates = {d for d, _ in find_dates(grounding)}
        remaining = reply
        for found, (start, end) in sorted(find_dates(reply), key=lambda x: x[1][0], reverse=True):
            if not _date_matches(found, allowed_dates):
                result.add("ungrounded_date", reply[start:end])
            remaining = remaining[:start] + " " + remaining[end:]
        allowed_numbers = _numbers(grounding)
        for token in _NUMBER_RE.findall(remaining):
            cleaned = token.replace("$", "").replace(",", "").rstrip(".")
            try:
                value = float(cleaned)
            except ValueError:
                continue
            if value not in allowed_numbers:
                result.add("ungrounded_number", token)
