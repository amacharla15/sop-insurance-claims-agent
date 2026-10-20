"""Provider clients against a local mock HTTP server.

No real API is called. This checks that the request our code builds is what
we intend (model, beta header, fallbacks, effort, structured-output schema)
and that the SDK response is parsed into an Extraction / reply text.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app.llm.client import AnthropicLLM, ExtractionContext, LLMError, OpenAILLM, make_llm
from app.llm.prompts import build_respond_messages
from app.sop.plan import TurnPlan
from app.sop.state import Phase

EXTRACTION_JSON = json.dumps({
    "identity": {"full_name": "Margaret Chen", "dob": "1985-03-15", "phone": None, "email": None,
                 "id_last4": "4472", "policy_number": "POL-9921"},
    "caller_role": "policyholder", "representative_name": None, "relationship_to_policyholder": None,
    "intents": ["denial_question"],
    "case_hints": {"claim_id": None, "case_type": "healthcare", "status": "denied", "month": 1, "year": None},
    "case_questions": [], "missing_document": None, "alternatives_unavailable": False,
    "scope": "in_scope", "emotion": "neutral", "emotion_intensity": "low", "refusal": "none",
    "refused_fields": [], "asks_why_verification": False, "wants_human": False, "wants_callback": False,
    "affirmation": None, "email_decision": None, "alternate_email": None, "done": False,
    "injection_attempt": False,
})
CONTEXT = ExtractionContext("VERIFY_ID", None, "Hello", False, "2026-10-20")


class MockAPI:
    def __init__(self):
        self.requests = []
        self.next_text = EXTRACTION_JSON
        self.stop_reason = "end_turn"
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                api.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
                if self.path.split("?")[0].endswith("/messages"):
                    payload = {"id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
                               "content": [{"type": "text", "text": api.next_text}],
                               "stop_reason": api.stop_reason, "stop_sequence": None,
                               "usage": {"input_tokens": 1, "output_tokens": 1}}
                else:
                    payload = {"id": "resp_1", "object": "response", "created_at": 0, "status": "completed",
                               "model": body["model"], "parallel_tool_calls": True, "tool_choice": "auto",
                               "tools": [], "output": [{
                                   "type": "message", "id": "m1", "status": "completed", "role": "assistant",
                                   "content": [{"type": "output_text", "text": api.next_text,
                                                "annotations": []}]}]}
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def mock_api(monkeypatch):
    api = MockAPI()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", api.url)
    monkeypatch.setenv("OPENAI_BASE_URL", api.url + "/v1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.delenv("LLM_EFFORT", raising=False)
    yield api
    api.server.shutdown()


def plan():
    p = TurnPlan(phase_before=Phase.VERIFY_ID, phase=Phase.VERIFY_ID, turn=1, goal="collect_identity")
    p.say("Thanks.")
    p.next_ask = "Could you share your date of birth?"
    return p


def test_anthropic_extract_request_and_parse(mock_api):
    llm = AnthropicLLM("test-key", "claude-opus-5-5")
    ex = llm.extract("I'm Margaret Chen ...", CONTEXT)
    assert ex.identity.full_name == "Margaret Chen" and ex.case_hints.month == 1
    req = mock_api.requests[0]
    assert req["path"].startswith("/v1/messages")
    body = req["body"]
    assert body["model"] == "claude-opus-5-5"
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in req["headers"].get("anthropic-beta", "")
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert "thinking" not in body and "temperature" not in body
    assert "Caller message" in body["messages"][0]["content"]
    assert "A reply that is only a name" in body["system"][0]["text"] if isinstance(body["system"], list) \
        else "A reply that is only a name" in body["system"]


def test_anthropic_respond_text(mock_api):
    mock_api.next_text = "Thanks! Could you share your date of birth?"
    llm = AnthropicLLM("test-key", "claude-opus-5-5")
    reply = llm.respond(plan(), [{"role": "assistant", "content": "Hello"}], "I'm Margaret")
    assert reply == "Thanks! Could you share your date of birth?"
    messages = mock_api.requests[0]["body"]["messages"]
    assert messages[0]["role"] == "user" and "Turn plan" in messages[-1]["content"]


def test_anthropic_refusal_raises(mock_api):
    mock_api.stop_reason = "refusal"
    with pytest.raises(LLMError):
        AnthropicLLM("test-key", "claude-opus-5-5").respond(plan(), [], "hi")


def test_effort_can_be_disabled(mock_api, monkeypatch):
    monkeypatch.setenv("LLM_EFFORT", "")
    mock_api.next_text = "ok"
    AnthropicLLM("test-key", "claude-haiku-4-5").respond(plan(), [], "hi")
    assert "output_config" not in mock_api.requests[0]["body"]


def test_openai_extract_and_respond(mock_api):
    llm = OpenAILLM("test-key", "gpt-6-astra")
    ex = llm.extract("I'm Margaret Chen ...", CONTEXT)
    assert ex.identity.id_last4 == "4472"
    body = mock_api.requests[0]["body"]
    assert mock_api.requests[0]["path"] == "/v1/responses"
    assert body["model"] == "gpt-6-astra"
    assert body["text"]["format"]["type"] == "json_schema" and body["text"]["format"]["strict"] is True
    mock_api.next_text = "Thanks!"
    assert llm.respond(plan(), [], "hi") == "Thanks!"


def test_make_llm_requires_key():
    with pytest.raises(LLMError):
        make_llm("anthropic", "claude-opus-5-5", None)
    assert make_llm("offline", "rules", None).name == "offline"


def test_respond_messages_mask_identity_and_start_with_user():
    history = [{"role": "assistant", "content": "Hello"},
               {"role": "user", "content": "My DOB is 1985-03-15, email margaret@email.com, SSN 4472"},
               {"role": "assistant", "content": "Thanks."}]
    messages = build_respond_messages(plan(), history, "phone 650-521-2836")
    assert messages[0]["role"] == "user"
    blob = json.dumps(messages)
    for secret in ("1985-03-15", "margaret@email.com", "4472", "650-521-2836"):
        assert secret not in blob


def test_extraction_prompt_covers_bare_name_replies():
    from app.llm.prompts import EXTRACTION_SYSTEM
    assert "A reply that is only a name" in EXTRACTION_SYSTEM
    assert "\"Margaret Chen.\"" in EXTRACTION_SYSTEM
    assert "goes in representative_name instead" in EXTRACTION_SYSTEM
    assert "\"Yes, that's the one\"" in EXTRACTION_SYSTEM and "never names" in EXTRACTION_SYSTEM
    assert "leave it null for a first" in EXTRACTION_SYSTEM


def test_judge_verdict_through_both_sdks(mock_api):
    from evals.judge import GROUNDED_SYSTEM, Verdict

    mock_api.next_text = json.dumps({"score": 4, "reasoning": "Supported.", "unsupported_claims": []})
    verdict = AnthropicLLM("test-key", "claude-opus-5-5").parse(GROUNDED_SYSTEM, "ALLOWED CONTENT: ...", Verdict)
    assert verdict.score == 4
    schema = json.dumps(mock_api.requests[-1]["body"]["output_config"]["format"]["schema"])
    assert '"enum": [1, 2, 3, 4, 5]' in schema

    verdict = OpenAILLM("test-key", "gpt-6-astra").parse(GROUNDED_SYSTEM, "ALLOWED CONTENT: ...", Verdict)
    assert verdict.score == 4
    assert mock_api.requests[-1]["body"]["text"]["format"]["strict"] is True
