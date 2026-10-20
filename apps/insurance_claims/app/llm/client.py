"""LLM clients used by the agent.

An LLM client does two things per turn:
  extract(): caller message -> Extraction (structured output, validated by Pydantic)
  respond(): TurnPlan -> reply text

Providers: Anthropic (default), OpenAI, and "offline" (a rule-based stand-in that
needs no API key; see offline.py).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol, TypeVar

from pydantic import BaseModel

from app.llm.schemas import Extraction
from app.sop.plan import TurnPlan


T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    pass


@dataclass(frozen=True)
class ExtractionContext:
    phase: str
    awaiting: str | None
    last_agent_message: str | None
    cleared: bool
    today: str = ""


class LLMClient(Protocol):
    name: str

    def extract(self, user_text: str, context: ExtractionContext) -> Extraction: ...

    def respond(self, plan: TurnPlan, history: list[dict], user_text: str) -> str: ...


def _effort() -> str | None:
    """LLM_EFFORT (default "low"); set it empty for models without effort support."""
    value = os.environ.get("LLM_EFFORT", "low").strip().lower()
    return value or None


class AnthropicLLM:
    name = "anthropic"
    # Server-side fallback: if the model declines a request for policy reasons,
    # the API retries on its default fallback model inside the same call.
    FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(self, api_key: str, model: str) -> None:
        import anthropic

        self.model = model
        self.client = anthropic.Anthropic(api_key=api_key, timeout=120.0, max_retries=2)

    def _common(self) -> dict:
        kwargs: dict = {"model": self.model, "max_tokens": 16000,
                        "betas": [self.FALLBACK_BETA], "fallbacks": "default"}
        effort = _effort()
        if effort:
            kwargs["output_config"] = {"effort": effort}
        return kwargs

    def parse(self, system: str, user: str, schema: type[T]) -> T:
        """One structured-output call: a single user message parsed into `schema`."""
        response = self.client.beta.messages.parse(
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
            **self._common(),
        )
        if response.stop_reason == "refusal":
            raise LLMError("the model declined to process the message")
        if response.parsed_output is None:
            raise LLMError(f"no structured output (stop_reason={response.stop_reason})")
        return response.parsed_output

    def extract(self, user_text: str, context: ExtractionContext) -> Extraction:
        from app.llm.prompts import EXTRACTION_SYSTEM, build_extraction_message

        return self.parse(EXTRACTION_SYSTEM, build_extraction_message(user_text, context), Extraction)

    def respond(self, plan: TurnPlan, history: list[dict], user_text: str) -> str:
        from app.llm.prompts import RESPOND_SYSTEM, build_respond_messages

        response = self.client.beta.messages.create(
            system=RESPOND_SYSTEM,
            messages=build_respond_messages(plan, history, user_text),
            **self._common(),
        )
        if response.stop_reason == "refusal":
            raise LLMError("the model declined to write a reply")
        return "".join(block.text for block in response.content if block.type == "text")


class OpenAILLM:
    name = "openai"

    def __init__(self, api_key: str, model: str) -> None:
        import openai

        self.model = model
        self.client = openai.OpenAI(api_key=api_key, timeout=120.0, max_retries=2)

    def parse(self, system: str, user: str, schema: type[T]) -> T:
        """One structured-output call: a single user message parsed into `schema`."""
        response = self.client.responses.parse(
            model=self.model,
            instructions=system,
            input=[{"role": "user", "content": user}],
            text_format=schema,
        )
        if response.output_parsed is None:
            raise LLMError("no structured output")
        return response.output_parsed

    def extract(self, user_text: str, context: ExtractionContext) -> Extraction:
        from app.llm.prompts import EXTRACTION_SYSTEM, build_extraction_message

        return self.parse(EXTRACTION_SYSTEM, build_extraction_message(user_text, context), Extraction)

    def respond(self, plan: TurnPlan, history: list[dict], user_text: str) -> str:
        from app.llm.prompts import RESPOND_SYSTEM, build_respond_messages

        response = self.client.responses.create(
            model=self.model,
            instructions=RESPOND_SYSTEM,
            input=build_respond_messages(plan, history, user_text),
        )
        return response.output_text


def make_llm(provider: str, model: str, api_key: str | None) -> LLMClient:
    if provider == "offline":
        from app.llm.offline import OfflineLLM

        return OfflineLLM()
    if not api_key:
        raise LLMError(f"No API key for {provider}. Set it in the environment or paste one in the UI.")
    if provider == "anthropic":
        return AnthropicLLM(api_key, model)
    if provider == "openai":
        return OpenAILLM(api_key, model)
    raise LLMError(f"Unknown provider {provider!r}")
