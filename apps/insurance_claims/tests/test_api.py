import json

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from tests.conftest import TODAY

MARGARET = ("I'm the policyholder. My name is Margaret Chen, policy POL-9921. I'm calling about my "
            "denied healthcare claim from January. DOB is 1985-03-15, SSN last four is 4472.")


@pytest.fixture
def client(tmp_path, monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LLM_PROVIDER", "LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)
    return TestClient(create_app(tmp_path, TODAY))


def start(client, **settings):
    return client.post("/api/sessions", json={"provider": "offline", **settings}).json()


def say(client, session_id, text):
    res = client.post(f"/api/sessions/{session_id}/messages", json={"text": text})
    assert res.status_code == 200, res.text
    return res.json()


def test_index_served(client):
    res = client.get("/")
    assert res.status_code == 200 and "harness" in res.text.lower()


def test_config(client):
    cfg = client.get("/api/config").json()
    assert cfg["providers"] == ["anthropic", "openai", "offline"]
    assert cfg["default_models"]["anthropic"] == "claude-opus-5-5"
    assert cfg["env_keys"] == {"anthropic": False, "openai": False}
    assert cfg["consent_scenarios"] == ["default", "timeout"]


def test_full_flow_over_http(client, tmp_path):
    s = start(client)
    sid = s["session_id"]
    assert s["inspector"]["phase"] == "VERIFY_ID" and s["history"][0]["role"] == "assistant"

    r = say(client, sid, MARGARET)
    ins = r["inspector"]
    assert ins["phase"] == "RESOLVE_INTENT" and ins["verification"]["verified"]
    assert ins["verification"]["field_types"] == ["dob", "full_name", "id_last4"]
    assert [c["tool"] for c in ins["tool_calls"]] == ["verify_identity", "list_claims"]
    # Inspector never carries identity values.
    blob = json.dumps(ins)
    for secret in ("Margaret Chen", "1985-03-15", "4472", "margaret@email.com", "POL-9921"):
        assert secret not in blob

    for text in ("Yes, that's the one.", "When's the appeal deadline?", "No, that's all, thanks."):
        r = say(client, sid, text)
    assert r["inspector"]["phase"] == "POST_PROCESS"
    assert r["inspector"]["email"]["preview"]["to_masked"] == "m*****@email.com"
    assert "to" not in r["inspector"]["email"]["preview"]

    r = say(client, sid, "Yes, please send it.")
    assert r["inspector"]["phase"] == "END"
    outbox = client.get("/api/outbox").json()["emails"]
    assert len(outbox) == 1 and outbox[0]["to_masked"] == "m*****@email.com" and "to" not in outbox[0]
    assert list((tmp_path / "traces").glob("*.json"))


def test_consent_toggle_and_reset(client):
    s = start(client)
    sid = s["session_id"]
    patched = client.patch(f"/api/sessions/{sid}", json={"consent_scenario": "timeout"}).json()
    assert patched["inspector"]["consent"]["scenario"] == "timeout"
    r = say(client, sid, "Hi, I'm David Chen, calling for my mother Margaret Chen. Her DOB is March 15, "
                         "1985 and her phone is 650-521-2836.")
    assert r["inspector"]["consent"]["status"] == "timed_out"
    assert not r["inspector"]["cleared_for_claim_data"]

    reset = client.post(f"/api/sessions/{sid}/reset").json()
    assert reset["session_id"] != sid
    assert reset["inspector"]["phase"] == "VERIFY_ID" and reset["inspector"]["turn"] == 0
    assert reset["inspector"]["consent"]["scenario"] == "timeout"
    assert client.get(f"/api/sessions/{sid}").status_code == 404


def test_missing_key_is_a_clear_error(client):
    s = client.post("/api/sessions", json={"provider": "anthropic"}).json()
    assert s["llm"]["key_source"] == "missing"
    res = client.post(f"/api/sessions/{s['session_id']}/messages", json={"text": "hi"})
    assert res.status_code == 400 and "API key" in res.json()["detail"]


def test_pasted_key_is_never_returned(client):
    s = client.post("/api/sessions", json={"provider": "anthropic", "api_key": "sk-ant-secret-123"}).json()
    assert s["llm"]["key_source"] == "pasted (memory only)"
    assert "sk-ant-secret-123" not in json.dumps(s)
    read = client.get(f"/api/sessions/{s['session_id']}").json()
    assert "sk-ant-secret-123" not in json.dumps(read)


def test_switching_provider_drops_pasted_key(client):
    s = client.post("/api/sessions", json={"provider": "anthropic", "api_key": "sk-ant-secret"}).json()
    r = client.patch(f"/api/sessions/{s['session_id']}", json={"provider": "openai"}).json()
    assert r["llm"] == {"provider": "openai", "model": "gpt-6-astra", "key_source": "missing"}


def test_unknown_session(client):
    assert client.post("/api/sessions/nope/messages", json={"text": "hi"}).status_code == 404


def test_empty_message_rejected(client):
    s = start(client)
    assert client.post(f"/api/sessions/{s['session_id']}/messages", json={"text": ""}).status_code == 422
