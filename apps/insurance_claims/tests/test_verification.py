import dataclasses

import pytest

from app.sop.verification import (MatchResult, match_identity, name_keys, normalize_dob,
                                  normalize_email, normalize_phone)


@pytest.mark.parametrize("raw", [
    "1985-03-15", "1985/03/15", "03/15/1985", "3/15/1985", "March 15 1985", "March 15, 1985",
    "Mar 15th, 1985", "15 March 1985", "15th of March, 1985", "born on march 15 1985",
])
def test_dob_formats_normalize(raw):
    assert normalize_dob(raw) == "1985-03-15"


def test_dob_day_first_when_unambiguous():
    assert normalize_dob("15/03/1985") == "1985-03-15"


@pytest.mark.parametrize("raw", ["02/30/1985", "sometime in 1985", "", None])
def test_dob_invalid(raw):
    assert normalize_dob(raw) is None


@pytest.mark.parametrize("raw", [
    "+16505212836", "+1 (650) 521-2836", "650-521-2836", "650.521.2836", "(650) 521 2836", "16505212836",
])
def test_phone_formats_normalize(raw):
    assert normalize_phone(raw) == "6505212836"


def test_phone_too_short():
    assert normalize_phone("521-2836") is None


def test_email_case_insensitive():
    assert normalize_email("  Margaret@Email.COM ") == "margaret@email.com"


def test_name_forms():
    assert name_keys("Ya Wen Li") & name_keys("Yawen Li")
    assert name_keys("Ya Wen Li") & name_keys("li ya wen")
    assert not name_keys("Margaret") & name_keys("Margaret Chen")


def test_margaret_name_dob_ssn(fixtures):
    result = match_identity({"full_name": "margaret chen", "dob": "1985-03-15", "id_last4": "4472"},
                            "POL-9921", fixtures.policyholders)
    assert result == MatchResult(True, "P9")


def test_two_fields_not_enough(fixtures):
    result = match_identity({"full_name": "Margaret Chen", "dob": "1985-03-15"}, "POL-9921",
                            fixtures.policyholders)
    assert not result.verified


def test_wrong_dob_fails(fixtures):
    result = match_identity({"full_name": "Margaret Chen", "dob": "1985-03-16", "id_last4": "4472"},
                            None, fixtures.policyholders)
    assert not result.verified and result.party_id is None


def test_three_of_four_matching_is_enough(fixtures):
    provided = {"full_name": "Margaret Chen", "dob": "1985-03-16", "id_last4": "4472",
                "email": "MARGARET@email.com"}
    assert match_identity(provided, None, fixtures.policyholders).verified


def test_fields_must_match_the_same_record(fixtures):
    # Name + DOB from Margaret, SSN last 4 from Ava Lopez.
    provided = {"full_name": "Margaret Chen", "dob": "1985-03-15", "id_last4": "9180"}
    assert not match_identity(provided, None, fixtures.policyholders).verified


def test_policy_number_does_not_count_but_conflict_blocks(fixtures):
    provided = {"full_name": "Margaret Chen", "dob": "1985-03-15", "id_last4": "4472"}
    assert not match_identity(provided, "POL-1044", fixtures.policyholders).verified
    assert not match_identity({"full_name": "Margaret Chen", "dob": "1985-03-15"}, "POL-9921",
                              fixtures.policyholders).verified


def test_national_id_last4_is_same_slot(fixtures):
    provided = {"full_name": "Ma Tian", "dob": "09/10/1964", "id_last4": "6688"}
    assert match_identity(provided, None, fixtures.policyholders) == MatchResult(True, "P12")


def test_ya_wen_li_alias_name_alias_email_national_id(fixtures):
    provided = {"full_name": "Yaven Li", "email": "yawen.li@example.com", "id_last4": "5317"}
    assert match_identity(provided, None, fixtures.policyholders) == MatchResult(True, "P13")


def test_match_result_has_no_per_field_detail():
    assert {f.name for f in dataclasses.fields(MatchResult)} == {"verified", "party_id"}
