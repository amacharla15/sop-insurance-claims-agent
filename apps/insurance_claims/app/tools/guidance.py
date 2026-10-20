"""Deterministic retrieval over required_document_guideline.json and claim_schema.json."""

from __future__ import annotations

import re

from app.tools.claims import canonical_document, join_documents
from app.tools.data import Fixtures

AMOUNT_FIELDS = ("expected_reimbursement_amount", "allowed_max_amount", "net_pay", "net_fee")


def _en(entry: dict | None) -> str | None:
    return entry.get("en") if entry else None


def get_document_guidance(fixtures: Fixtures, document: str, case_type: str) -> dict:
    g = fixtures.guidelines
    canonical = canonical_document(document)
    return {
        "document": document,
        "guideline_key": canonical,
        "document_text": _en(g["document_guidance"].get(canonical)) if canonical else None,
        "case_type_text": _en(g["case_type_guidance"].get(case_type)),
        "default_text": _en(g["default_guidance"]),
    }


def get_alternative_guidance(fixtures: Fixtures, document: str) -> dict:
    alternatives = fixtures.guidelines["document_alternative_guidance"]
    canonical = canonical_document(document)
    specific = _en(alternatives.get(canonical)) if canonical else None
    return {
        "document": document,
        "guideline_key": canonical,
        "text": specific or _en(alternatives["default"]),
        "is_default": specific is None,
    }


def processing_time(fixtures: Fixtures) -> str:
    return _en(fixtures.guidelines["claim_followup_settings"]["average_processing_time_after_submission"])


def human_review_text(fixtures: Fixtures) -> str:
    return _en(fixtures.guidelines["claim_followup_settings"]["human_review_after_document_alternatives_exhausted"])


def _normalize_text(text: str) -> str:
    text = text.lower().replace("’", "'")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", text)).strip()


def _phrase_score(entry: dict, text: str) -> int:
    """Length of the longest match_any phrase found in the text (0 = none)."""
    return max((len(p) for p in entry.get("match_any", []) if p in text), default=0)


def get_followup_guidance(fixtures: Fixtures, claim: dict, intent: str,
                          user_text: str, topic: str | None = None) -> dict:
    """Pick a claim_followup_guidance entry and fill its template.

    Candidates must list `intent` in intent_hints (and the claim must have
    documents if the entry requires them). If `topic` names a candidate it
    wins; otherwise the candidate with the longest matching phrase wins.
    With no candidate, the claim_followup_fallback text is returned.
    """
    g = fixtures.guidelines
    docs = claim.get("documents_needed", [])
    text = _normalize_text(user_text or "")
    candidates = [
        e for e in g["claim_followup_guidance"]
        if intent in e["intent_hints"] and (docs or not e.get("requires_documents"))
    ]
    phrase_matches = sorted(
        (e for e in candidates if _phrase_score(e, text) > 0),
        key=lambda e: _phrase_score(e, text), reverse=True,
    )
    chosen = None
    if topic:
        chosen = next((e for e in candidates if e["topic"] == topic), None)
    if chosen is None and phrase_matches:
        chosen = phrase_matches[0]
    if chosen is None:
        return {"topic": "fallback", "text": _en(g["claim_followup_fallback"]), "fallback": True,
                "phrase_matches": []}
    filled = chosen["en"].format(
        case_id=claim["case_id"],
        documents=join_documents(docs),
        average_processing_time_after_submission=processing_time(fixtures),
    )
    return {"topic": chosen["topic"], "text": filled, "fallback": False,
            "phrase_matches": [e["topic"] for e in phrase_matches]}


def explain_claim_fields(fixtures: Fixtures, claim: dict) -> list[dict]:
    descriptions = fixtures.claim_schema["field_descriptions"]
    return [
        {"field": f, "value": claim[f], "description": descriptions[f]["description"]}
        for f in AMOUNT_FIELDS if f in claim
    ]
