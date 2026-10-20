"""Mock consent service for third-party callers.

A consent request is sent to the policyholder; each poll returns the next
status from the selected scenario's `status_sequence`. If the sequence runs
out without a final answer, the request has timed out.
"""

from __future__ import annotations

import uuid

from app.sop.state import ConsentState

FINAL_STATUSES = {"approved", "denied"}


def find_representative(representatives: list[dict], rep_name: str | None,
                        party_id: str) -> dict | None:
    if not rep_name:
        return None
    wanted = " ".join(rep_name.lower().split())
    for rep in representatives:
        if rep["buyer_party_id"] == party_id and " ".join(rep["rep_name"].lower().split()) == wanted:
            return rep
    return None


def send_consent_request(consent: ConsentState, scenarios: dict, party_id: str,
                         rep_name: str) -> dict:
    if consent.scenario not in scenarios:
        raise ValueError(f"unknown consent scenario {consent.scenario!r}")
    consent.request_id = "CR-" + uuid.uuid4().hex[:6].upper()
    consent.status = "pending"
    consent.polls = []
    return {"request_id": consent.request_id, "party_id": party_id,
            "representative": rep_name, "scenario": consent.scenario}


def poll_consent(consent: ConsentState, scenarios: dict) -> dict:
    sequence = scenarios[consent.scenario]["status_sequence"]
    index = len(consent.polls)
    if index >= len(sequence):
        consent.status = "timed_out"
        return {"status": consent.status, "exhausted": True}
    status = sequence[index]
    consent.polls.append(status)
    exhausted = len(consent.polls) >= len(sequence)
    if status in FINAL_STATUSES:
        consent.status = status
    elif exhausted:
        consent.status = "timed_out"
    return {"status": status, "exhausted": exhausted, "poll": index + 1}
