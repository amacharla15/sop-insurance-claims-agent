from app.sop.memory import Memory
from tests.fakes import X


def test_values_stored_with_turn_regardless_of_phase():
    memory = Memory()
    changed = memory.merge(X(identity={"full_name": "Margaret Chen"}, intents=["denial_question"],
                             case_hints={"case_type": "healthcare", "status": "denied", "month": 1}), turn=1)
    assert memory.get("full_name") == "Margaret Chen" and memory.turn_of("full_name") == 1
    assert memory.case_hints() == {"case_type": "healthcare", "status": "denied", "month": 1}
    assert "intent:denial_question" in changed
    assert memory.intents == [("denial_question", 1)]


def test_correction_overwrites_and_keeps_history():
    memory = Memory()
    memory.merge(X(identity={"dob": "1985-03-16"}), turn=2)
    changed = memory.merge(X(identity={"dob": "March 15, 1985"}), turn=4)
    assert changed == ["dob"]
    assert memory.get("dob") == "1985-03-15" and memory.turn_of("dob") == 4
    assert memory.slots["dob"].history == [("1985-03-16", 2)]


def test_same_value_in_another_format_is_not_a_change():
    memory = Memory()
    memory.merge(X(identity={"phone": "+16505212836"}), turn=1)
    assert memory.merge(X(identity={"phone": "(650) 521-2836"}), turn=2) == []


def test_policy_number_not_an_identity_field():
    memory = Memory()
    memory.merge(X(identity={"policy_number": "pol 9921", "full_name": "Margaret Chen"}), turn=1)
    assert memory.get("policy_number") == "POL-9921"
    assert set(memory.identity_values()) == {"full_name"}


def test_masked_view_hides_values():
    memory = Memory()
    memory.merge(X(identity={"full_name": "Margaret Chen", "dob": "1985-03-15", "phone": "650-521-2836",
                             "email": "margaret@email.com", "id_last4": "4472"}), turn=1)
    masked = str(memory.masked())
    for secret in ("Margaret", "1985", "650-521", "margaret@", "4472"):
        assert secret not in masked
    assert "m*****@email.com" in masked
