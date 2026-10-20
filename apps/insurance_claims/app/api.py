"""FastAPI app: chat endpoints, harness inspector state, outbox viewer, static UI.

Run: uvicorn app.api:app --port 8000
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import config
from app.agent import Agent, inspector_view
from app.llm.client import LLMClient, LLMError, make_llm
from app.sop.state import SessionState
from app.tools.data import default_fixtures
from app.tools.records import RecordStore
from app.tools.runner import Toolbox
from app.trace import TraceLogger

Provider = Literal["anthropic", "openai", "offline"]
Scenario = Literal["default", "timeout"]


class SessionSettings(BaseModel):
    provider: Optional[Provider] = None
    model: Optional[str] = None
    # A pasted key lives only in this process's memory for this session. It is
    # never logged, written to disk, or returned by the API.
    api_key: Optional[str] = Field(None, repr=False)
    consent_scenario: Optional[Scenario] = None


class MessageIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)


@dataclass
class SessionHandle:
    state: SessionState
    provider: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    llm: LLMClient | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def key_source(self) -> str:
        if self.provider == "offline":
            return "not needed"
        if self.api_key:
            return "pasted (memory only)"
        return "environment" if config.env_api_key(self.provider) else "missing"

    def get_llm(self) -> LLMClient:
        if self.llm is None:
            key = self.api_key or config.env_api_key(self.provider)
            self.llm = make_llm(self.provider, self.model, key)
        return self.llm


def create_app(data_root: Path | None = None, today: date | None = None) -> FastAPI:
    fixtures = default_fixtures()
    root = Path(data_root) if data_root else config.data_dir()
    store = RecordStore(root)
    toolbox = Toolbox(fixtures, store, today or config.today())
    names = [p["name"] for p in fixtures.policyholders] + \
            [a for p in fixtures.policyholders for a in p.get("name_aliases", [])] + \
            [r["rep_name"] for r in fixtures.representatives]
    agent = Agent(toolbox, TraceLogger(root, names))
    sessions: dict[str, SessionHandle] = {}

    api = FastAPI(title="SOP-Guided Insurance Claims Agent")

    def get(session_id: str) -> SessionHandle:
        handle = sessions.get(session_id)
        if handle is None:
            raise HTTPException(404, "Unknown session. Start a new one.")
        return handle

    def llm_info(handle: SessionHandle) -> dict:
        return {"provider": handle.provider, "model": handle.model, "key_source": handle.key_source()}

    def session_payload(handle: SessionHandle, result=None) -> dict:
        return {"session_id": handle.state.session_id, "llm": llm_info(handle),
                "inspector": inspector_view(handle.state, result),
                "history": handle.state.history}

    def apply_settings(handle: SessionHandle, settings: SessionSettings) -> None:
        if settings.provider and settings.provider != handle.provider:
            handle.provider = settings.provider
            handle.model = settings.model or config.default_model(settings.provider)
            handle.api_key = None
            handle.llm = None
        if settings.model and settings.model != handle.model:
            handle.model = settings.model.strip()
            handle.llm = None
        if settings.api_key is not None:
            handle.api_key = settings.api_key.strip() or None
            handle.llm = None
        if settings.consent_scenario:
            handle.state.consent.scenario = settings.consent_scenario

    @api.get("/", include_in_schema=False)
    def index():
        return FileResponse(config.STATIC_DIR / "index.html")

    @api.get("/api/config")
    def get_config():
        return {
            "providers": list(config.PROVIDERS),
            "default_provider": config.default_provider(),
            "default_models": {p: config.default_model(p) for p in config.PROVIDERS},
            "env_keys": {p: bool(config.env_api_key(p)) for p in ("anthropic", "openai")},
            "consent_scenarios": list(fixtures.consent_scenarios),
            "today": toolbox.today.isoformat(),
        }

    @api.post("/api/sessions")
    def create_session(settings: SessionSettings):
        provider = settings.provider or config.default_provider()
        state = agent.new_session(settings.consent_scenario or "default")
        handle = SessionHandle(state=state, provider=provider,
                               model=settings.model or config.default_model(provider))
        apply_settings(handle, settings.model_copy(update={"provider": None, "model": None,
                                                           "consent_scenario": None}))
        sessions[state.session_id] = handle
        return session_payload(handle)

    @api.get("/api/sessions/{session_id}")
    def read_session(session_id: str):
        return session_payload(get(session_id))

    @api.patch("/api/sessions/{session_id}")
    def update_session(session_id: str, settings: SessionSettings):
        handle = get(session_id)
        with handle.lock:
            apply_settings(handle, settings)
        return session_payload(handle)

    @api.post("/api/sessions/{session_id}/reset")
    def reset_session(session_id: str):
        old = get(session_id)
        with old.lock:
            state = agent.new_session(old.state.consent.scenario)
            handle = SessionHandle(state=state, provider=old.provider, model=old.model,
                                   api_key=old.api_key, llm=old.llm)
            sessions.pop(session_id, None)
            sessions[state.session_id] = handle
        return session_payload(handle)

    @api.post("/api/sessions/{session_id}/messages")
    def send_message(session_id: str, message: MessageIn):
        handle = get(session_id)
        with handle.lock:
            try:
                llm = handle.get_llm()
            except LLMError as exc:
                raise HTTPException(400, str(exc))
            result = agent.handle(handle.state, message.text.strip(), llm)
        payload = session_payload(handle, result)
        payload["reply"] = result.reply
        return payload

    @api.get("/api/outbox")
    def outbox():
        emails = []
        for record in store.outbox():
            record = dict(record)
            record.pop("to", None)  # the viewer shows the masked address only
            emails.append(record)
        return {"emails": emails}

    @api.get("/api/health")
    def health():
        return {"ok": True}

    return api


app = create_app()
