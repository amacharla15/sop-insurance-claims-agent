"""Loads the fixture JSON files once and exposes them as plain Python data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.config import FIXTURES_DIR


@dataclass(frozen=True)
class Fixtures:
    policyholders: list[dict]
    representatives: list[dict]
    claims: list[dict]
    guidelines: dict
    claim_schema: dict
    consent_scenarios: dict


def _read(directory: Path, name: str):
    with open(directory / name, encoding="utf-8") as fh:
        return json.load(fh)


def load_fixtures(directory: Path = FIXTURES_DIR) -> Fixtures:
    return Fixtures(
        policyholders=_read(directory, "policyholders.json"),
        representatives=_read(directory, "representatives.json"),
        claims=_read(directory, "claims.json"),
        guidelines=_read(directory, "required_document_guideline.json"),
        claim_schema=_read(directory, "claim_schema.json"),
        consent_scenarios=_read(directory, "consent_scenarios.json"),
    )


@lru_cache(maxsize=1)
def default_fixtures() -> Fixtures:
    return load_fixtures()
