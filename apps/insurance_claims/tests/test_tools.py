import pytest

from app.sop.state import ConsentState, Phase, SessionState
from app.tools import claims as claim_tools
from app.tools import guidance
from app.tools.consent import find_representative, poll_consent, send_consent_request
from app.tools.runner import ToolNotAllowed, ToolRunner


def test_every_needed_document_has_an_explicit_alias(fixtures):
    for claim in fixtures.claims:
        for doc in claim.get("documents_needed", []):
            assert doc in claim_tools.DOCUMENT_ALIASES, doc
            key = claim_tools.DOCUMENT_ALIASES[doc]
            assert key is None or key in fixtures.guidelines["document_guidance"]


def test_filter_claims_by_hints(fixtures):
    p9 = claim_tools.list_claims(fixtures, "P9")
    assert [c["case_id"] for c in claim_tools.filter_claims(
        p9, {"case_type": "healthcare", "status": "denied", "month": 1})] == ["CL-2048"]
    assert {c["case_id"] for c in claim_tools.filter_claims(p9, {"case_type": "healthcare"})} == \
        {"CL-2048", "CL-2011"}
    assert claim_tools.filter_claims(p9, {"case_type": "dental", "status": "denied"}) == []


def test_resolve_document_mention(fixtures):
    claim = claim_tools.get_claim(fixtures, "CL-2048")
    assert claim_tools.resolve_document_mention("I don't have the pathology report", claim) == "pathology report"
    assert claim_tools.resolve_document_mention("can't get the visit note", claim) == "office note"
    assert claim_tools.resolve_document_mention("no photos", claim) is None


def test_document_guidance_uses_alias(fixtures):
    g = guidance.get_document_guidance(fixtures, "pathology report", "healthcare")
    assert g["guideline_key"] == "original pathology report"
    assert "specimen details" in g["document_text"]
    assert "treating provider or facility name" in g["case_type_text"]


def test_document_without_guideline_falls_back(fixtures):
    g = guidance.get_document_guidance(fixtures, "diagnosis report", "healthcare")
    assert g["document_text"] is None and g["default_text"]


def test_alternative_guidance(fixtures):
    specific = guidance.get_alternative_guidance(fixtures, "pathology report")
    assert not specific["is_default"] and "replacement copy" in specific["text"]
    default = guidance.get_alternative_guidance(fixtures, "diagnosis report")
    assert default["is_default"]


@pytest.mark.parametrize("text,topic", [
    ("How do I submit these?", "submission_method"),
    ("how long after I send it?", "processing_time_after_submission"),
    ("How soon do I need to submit them?", "submission_timing"),
    ("Can I send a scan or does it need to be a PDF?", "file_format_requirements"),
    ("Will I get confirmation?", "receipt_confirmation"),
])
def test_followup_selected_by_phrase(fixtures, text, topic):
    claim = claim_tools.get_claim(fixtures, "CL-2048")
    r = guidance.get_followup_guidance(fixtures, claim, "document_submission", text)
    assert r["topic"] == topic
    assert "CL-2048" in r["text"] and "{" not in r["text"]


def test_followup_fills_templates(fixtures):
    claim = claim_tools.get_claim(fixtures, "CL-2048")
    r = guidance.get_followup_guidance(fixtures, claim, "status_inquiry", "how long does it take")
    assert "usually less than a week" in r["text"]
    assert "the pathology report and the office note" in r["text"]


def test_followup_topic_wins_and_intent_filters(fixtures):
    claim = claim_tools.get_claim(fixtures, "CL-2048")
    r = guidance.get_followup_guidance(fixtures, claim, "document_submission", "anything",
                                       topic="missing_required_material_alternatives")
    assert r["topic"] == "missing_required_material_alternatives"
    # submission_method is not hinted for status_inquiry, so it can't be chosen.
    r = guidance.get_followup_guidance(fixtures, claim, "status_inquiry", "how do i submit")
    assert r["topic"] != "submission_method"


def test_followup_fallback(fixtures):
    claim = claim_tools.get_claim(fixtures, "CL-2048")
    assert guidance.get_followup_guidance(fixtures, claim, "document_submission", "hmm")["fallback"]
    closed = claim_tools.get_claim(fixtures, "CL-2011")  # no documents needed
    assert guidance.get_followup_guidance(fixtures, closed, "document_submission", "how do i submit")["fallback"]


def test_explain_claim_fields(fixtures):
    claim = claim_tools.get_claim(fixtures, "CL-2048")
    rows = guidance.explain_claim_fields(fixtures, claim)
    assert [r["field"] for r in rows] == list(guidance.AMOUNT_FIELDS)
    assert rows[1]["value"] == "1450.00" and "maximum amount" in rows[1]["description"]


def test_consent_default_sequence(fixtures):
    consent = ConsentState(scenario="default")
    send_consent_request(consent, fixtures.consent_scenarios, "P9", "David Chen")
    assert poll_consent(consent, fixtures.consent_scenarios)["status"] == "pending"
    assert consent.status == "pending"
    assert poll_consent(consent, fixtures.consent_scenarios)["status"] == "approved"
    assert consent.status == "approved"


def test_consent_timeout_sequence(fixtures):
    consent = ConsentState(scenario="timeout")
    send_consent_request(consent, fixtures.consent_scenarios, "P9", "David Chen")
    statuses = [poll_consent(consent, fixtures.consent_scenarios)["status"] for _ in range(5)]
    assert statuses == ["pending"] * 5
    assert consent.status == "timed_out"


def test_find_representative(fixtures):
    assert find_representative(fixtures.representatives, "david chen", "P9")["relationship"] == "son"
    assert find_representative(fixtures.representatives, "David Chen", "P7") is None
    assert find_representative(fixtures.representatives, None, "P9") is None


def test_runner_blocks_tools_outside_phase(toolbox):
    state = SessionState(session_id="t")
    runner = ToolRunner(toolbox, state)
    with pytest.raises(ToolNotAllowed):
        runner.run("get_claim", case_id="CL-2048")
    assert runner.calls[-1]["blocked"] is True
    state.phase = Phase.PROCESS_CASE
    assert runner.run("get_claim", case_id="CL-2048")["status"] == "denied"
    state.phase = Phase.END
    with pytest.raises(ToolNotAllowed):
        runner.run("get_claim", case_id="CL-2048")


def test_runner_logs_no_identity_values(toolbox):
    state = SessionState(session_id="t")
    runner = ToolRunner(toolbox, state)
    runner.run("verify_identity", provided={"full_name": "Margaret Chen", "dob": "1985-03-15",
                                            "id_last4": "4472"}, policy_number=None)
    logged = str(runner.calls)
    assert "Margaret" not in logged and "4472" not in logged and "1985" not in logged
