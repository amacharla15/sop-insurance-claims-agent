import pytest

from app.guards import OutputGuard


@pytest.fixture
def guard(fixtures):
    return OutputGuard(fixtures.claims)


@pytest.mark.parametrize("reply,kind", [
    ("Your claim CL-2048 is on file.", "claim_id_before_verification"),
    ("The allowed amount was $1,450.00.", "amount_before_verification"),
    ("It was filed on January 12.", "claim_date_before_verification"),
    ("It was filed on 2026-01-12.", "claim_date_before_verification"),
    ("We are missing the pathology report.", "denial_reason_before_verification"),
    ("I see the claim was closed.", "status_before_verification"),
])
def test_claim_facts_blocked_before_verification(guard, reply, kind):
    result = guard.check(reply, cleared=False, grounding="", caller_text="hi")
    assert result.blocked
    assert kind in [t["type"] for t in result.triggers]


def test_echoing_callers_own_status_word_is_allowed(guard):
    caller = "I'm calling about my denied healthcare claim from January"
    reply = "I can look into your denied claim as soon as you're verified."
    assert not guard.check(reply, cleared=False, grounding="", caller_text=caller).blocked
    assert guard.check(reply, cleared=False, grounding="", caller_text="hello").blocked


def test_safe_verification_reply_passes(guard):
    reply = ("I have your full name and policy number. I just need two more of: your date of birth, "
             "phone number, email address, or the last 4 digits of your SSN or national ID.")
    assert not guard.check(reply, cleared=False, grounding="", caller_text="hi").blocked


def test_ungrounded_number_flagged_after_verification(guard):
    grounding = "The average processing time is usually less than a week."
    result = guard.check("It usually takes 5 business days.", cleared=True, grounding=grounding, caller_text="")
    assert result.blocked and result.triggers[0]["type"] == "ungrounded_number"


def test_grounded_numbers_and_dates_pass(guard):
    grounding = ("Allowed maximum: $1,450.00. The appeal deadline for claim CL-2048 was March 18, 2026, "
                 "and that date has already passed.")
    reply = "The allowed maximum on CL-2048 is $1,450.00, and the appeal deadline was 2026-03-18."
    assert not guard.check(reply, cleared=True, grounding=grounding, caller_text="").blocked


def test_ungrounded_date_flagged(guard):
    grounding = "The appeal deadline for claim CL-2048 was March 18, 2026."
    result = guard.check("You can still appeal until April 30.", cleared=True, grounding=grounding,
                         caller_text="")
    assert [t["type"] for t in result.triggers] == ["ungrounded_date"]
