from __future__ import annotations

from datetime import date

import pytest

from app.agent import Agent
from app.tools.data import default_fixtures
from app.tools.records import RecordStore
from app.tools.runner import Toolbox
from app.trace import TraceLogger
from tests.fakes import ScriptedLLM

TODAY = date(2026, 10, 20)


class Conversation:
    """Drives the real Agent with a ScriptedLLM, one caller message at a time."""

    def __init__(self, agent: Agent, consent_scenario: str = "default") -> None:
        self.agent = agent
        self.llm = ScriptedLLM()
        self.state = agent.new_session(consent_scenario)
        self.results = []

    def say(self, text, extraction=None, reply=None):
        from app.llm.schemas import Extraction
        self.llm.queue(extraction or Extraction(), reply)
        result = self.agent.handle(self.state, text, self.llm)
        self.results.append(result)
        return result

    @property
    def phase(self) -> str:
        return self.state.phase.value


@pytest.fixture
def fixtures():
    return default_fixtures()


@pytest.fixture
def store(tmp_path):
    return RecordStore(tmp_path)


@pytest.fixture
def toolbox(fixtures, store):
    return Toolbox(fixtures, store, TODAY)


@pytest.fixture
def agent(toolbox, tmp_path, fixtures):
    names = [p["name"] for p in fixtures.policyholders]
    return Agent(toolbox, TraceLogger(tmp_path, names))


@pytest.fixture
def convo(agent):
    return Conversation(agent)


@pytest.fixture
def make_convo(agent):
    return lambda scenario="default": Conversation(agent, scenario)
