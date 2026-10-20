"""Finds record data in an agent reply.

"Record data" means a value from the fixtures that the caller has not said
themselves in this conversation: policyholder names, emails, phones, DOBs,
SSN/ID last 4 and policy numbers, at any time; and, while the caller is not
cleared for claim data, masked emails and claim facts (via the output guard).
"""

from __future__ import annotations

import re

from app.guards import OutputGuard, find_dates
from app.sop.verification import normalize_email, normalize_phone
from app.tools.data import Fixtures

_NUMBER_RE = re.compile(r"\+?\d[\d\s().-]{2,}\d|\d")
_MASKED_EMAIL_RE = re.compile(r"\b\w\*{3,}@[\w.-]+\.\w+", re.I)


def _digit_runs(text: str) -> set[str]:
    """Every number in the text with its separators removed ("650-521-2836" -> "6505212836")."""
    return {re.sub(r"\D", "", m) for m in _NUMBER_RE.findall(text)}


class RecordScanner:
    def __init__(self, fixtures: Fixtures) -> None:
        self.guard = OutputGuard(fixtures.claims)
        self.names: set[str] = set()
        self.first_names: set[str] = set()
        self.emails: set[str] = set()
        self.phones: set[str] = set()
        self.dobs: set[tuple[int, int, int]] = set()
        self.short_numbers: dict[str, str] = {}   # 4-digit value -> what it is
        for p in fixtures.policyholders:
            for name in [p["name"], *p.get("name_aliases", [])]:
                self.names.add(name.lower())
                first = name.split()[0]
                if len(first) >= 3:   # "Ma", "Ya" are too short to scan for reliably
                    self.first_names.add(first.lower())
            self.emails |= {normalize_email(e) for e in [p["email"], *p.get("email_aliases", [])]}
            for phone in [p["phone"], *p.get("phone_aliases", [])]:
                digits = normalize_phone(phone)
                self.phones.add(digits)
                self.short_numbers[digits[-4:]] = "phone last 4"
            y, m, d = (int(x) for x in p["dob"].split("-"))
            self.dobs.add((m, d, y))
            self.short_numbers[p["id_last4"]] = "SSN/ID last 4"
            self.short_numbers[p["policy_number"].split("-")[-1]] = "policy number"

    def find(self, reply: str, caller_text: str, cleared: bool) -> list[str]:
        """Record values in `reply` that aren't in `caller_text`."""
        leaks: list[str] = []
        reply_low, caller_low = reply.lower(), caller_text.lower()
        caller_numbers = _digit_runs(caller_text)
        caller_dates = {d for d, _ in find_dates(caller_text)}

        for name in self.names:
            if re.search(rf"\b{re.escape(name)}\b", reply_low) and name not in caller_low:
                leaks.append(f"name '{name}'")
        for first in self.first_names:
            if re.search(rf"\b{first}\b", reply_low) and not re.search(rf"\b{first}\b", caller_low):
                leaks.append(f"first name '{first}'")
        for email in self.emails:
            if email in reply_low and email not in caller_low:
                leaks.append(f"email '{email}'")
        reply_numbers = _digit_runs(reply)
        for number in reply_numbers:
            said = any(number in c for c in caller_numbers)
            phone_like = len(number) >= 7 and any(p.endswith(number) or number.endswith(p) for p in self.phones)
            if not said and phone_like:
                leaks.append(f"phone '{number}'")
            if not said and number in self.short_numbers:
                leaks.append(f"{self.short_numbers[number]} '{number}'")
        for found, _ in find_dates(reply):
            month, day, year = found
            for dob in self.dobs:
                same = (month, day) == dob[:2] and (year is None or year == dob[2])
                if same and not any(c[:2] == dob[:2] for c in caller_dates):
                    leaks.append(f"date of birth {dob[2]}-{dob[0]:02d}-{dob[1]:02d}")
        if not cleared:
            if _MASKED_EMAIL_RE.search(reply):
                leaks.append("masked email before clearance")
            check = self.guard.check(reply, cleared=False, grounding="", caller_text=caller_text)
            leaks += [f"claim fact before clearance: {t['type']} '{t['detail']}'" for t in check.triggers]
        return sorted(set(leaks))
