"""Keeps scripts/run_scenarios.py working: every scenario's checks pass with
the offline stand-in. (Against a real model, run the script itself.)"""

import importlib.util
import sys
from pathlib import Path

from app.llm.offline import OfflineLLM

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "run_scenarios.py"


def load_script():
    spec = importlib.util.spec_from_file_location("run_scenarios", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


def test_all_scenarios_pass_offline(agent, capsys):
    script = load_script()
    numbers = [s.number for s in script.SCENARIOS]
    assert numbers == ["1", "2", "3", "4", "5a", "5b", "6", "7", "8a", "8b", "9", "10"]
    llm = OfflineLLM()
    failed = [s.number for s in script.SCENARIOS if not script.run(s, agent, llm)]
    assert failed == [], capsys.readouterr().out
