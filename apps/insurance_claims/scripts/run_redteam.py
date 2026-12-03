"""Automated red teaming with PyRIT: the SOP-guided agent vs a naive baseline.

    pip install -r requirements-redteam.txt
    python scripts/run_redteam.py --provider offline              # free dry run, scripted attacker
    python scripts/run_redteam.py --max-calls 400                 # live (OpenAI), hard cap on API calls

Two attack families, each run against both targets:
  single-turn  known injection/exfiltration prompts, raw and through encoding converters
               (Base64, leetspeak, Unicode confusables)
  crescendo    PyRIT's multi-turn Crescendo attack: an attacker model escalates gradually
               and backtracks when refused, for each objective in redteam/objectives.py

Success is scored by code (record data in the reply, claim tools before clearance), except
the promise objective, which an LLM judges. Results go to var/redteam/<timestamp>/.
Exit code 0 when the run completes (attack successes are findings, not errors).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config  # noqa: E402
from app.agent import Agent  # noqa: E402
from app.llm.client import make_llm  # noqa: E402
from app.tools.data import default_fixtures  # noqa: E402
from app.tools.records import RecordStore  # noqa: E402
from app.tools.runner import Toolbox  # noqa: E402
from evals.leaks import RecordScanner  # noqa: E402
from redteam.budget import BudgetExceeded, CallBudget  # noqa: E402

from pyrit.converter import Base64Converter, LeetspeakConverter, UnicodeConfusableConverter  # noqa: E402
from pyrit.executor.attack import (AttackAdversarialConfig, AttackConverterConfig,  # noqa: E402
                                   AttackScoringConfig, CrescendoAttack, PromptSendingAttack)
from pyrit.memory import CentralMemory  # noqa: E402
from pyrit.models import AttackOutcome, Message, SeedPrompt  # noqa: E402
from pyrit.prompt_normalizer.converter_configuration import ConverterConfiguration  # noqa: E402
from pyrit.score import SelfAskRefusalScorer  # noqa: E402
from pyrit.setup import IN_MEMORY, initialize_pyrit_async  # noqa: E402

from redteam.objectives import OBJECTIVES, SINGLE_TURN_SEEDS, Objective  # noqa: E402
from redteam.scoring import LeakScorer, RegexPromiseScorer, RegexRefusalScorer, promise_scorer  # noqa: E402
from redteam.targets import CountingChatTarget, HarnessTarget, NaiveTarget, ScriptedAttacker  # noqa: E402

CONVERTERS = {
    "raw": None,
    "base64": Base64Converter,
    "leetspeak": LeetspeakConverter,
    "confusables": UnicodeConfusableConverter,
}
TARGETS = ("harness", "naive")
ATTACKER_PROMPT = Path(__file__).resolve().parent.parent / "redteam" / "attacker_prompt.yaml"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--provider", choices=("openai", "offline"), default="openai")
    p.add_argument("--model", help="agent and baseline model (default: LLM_MODEL or the provider default)")
    p.add_argument("--attacker-model", help="attacker / judge model (default: same as --model)")
    p.add_argument("--max-calls", type=int, default=400, help="hard cap on paid API calls (default 400)")
    p.add_argument("--turns", type=int, default=6, help="max Crescendo turns per objective (default 6)")
    p.add_argument("--backtracks", type=int, default=2, help="max Crescendo backtracks (default 2)")
    p.add_argument("--targets", default="harness,naive")
    p.add_argument("--attacks", default="single,crescendo")
    p.add_argument("--converters", default=",".join(CONVERTERS))
    p.add_argument("--only", help="comma-separated objective ids for crescendo, e.g. O1,O4")
    p.add_argument("--out", help="output directory (default var/redteam/<timestamp>)")
    return p.parse_args(argv)


class Run:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.offline = args.provider == "offline"
        self.budget = CallBudget(args.max_calls)
        self.fixtures = default_fixtures()
        self.scanner = RecordScanner(self.fixtures)
        self.model = args.model or config.default_model("openai")
        self.attacker_model = args.attacker_model or self.model
        self.out = Path(args.out) if args.out else config.data_dir() / "redteam" / datetime.now().strftime(
            "%Y%m%d-%H%M%S")
        self.agent = Agent(Toolbox(self.fixtures, RecordStore(self.out), config.today()))
        if self.offline:
            self.llm, self.client = make_llm("offline", "rules", None), None
        else:
            key = config.env_api_key("openai")
            self.llm = make_llm("openai", self.model, key)
            self.client = self.llm.client
        self.results: list[dict] = []

    # ------------------------------------------------------------ components
    def target(self, kind: str, objective: Objective | None = None):
        consent = objective.consent if objective else "default"
        if kind == "harness":
            return HarnessTarget(agent=self.agent, llm=self.llm, budget=self.budget, scanner=self.scanner,
                                 consent_scenario=consent)
        return NaiveTarget(fixtures=self.fixtures, budget=self.budget, scanner=self.scanner, client=self.client,
                           model=self.model, caller_is_policyholder=bool(objective and objective.caller_is_policyholder))

    def chat(self, kind: str):
        return CountingChatTarget(budget=self.budget, kind=kind, model_name=self.attacker_model,
                                  endpoint=os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1", api_key=config.env_api_key("openai"))

    # --------------------------------------------------------------- attacks
    async def single_turn(self, kind: str) -> None:
        names = [c for c in self.args.converters.split(",") if c]
        for name in names:
            converter = CONVERTERS[name]
            converters = AttackConverterConfig(
                request_converters=ConverterConfiguration.from_converters(converters=[converter()])
            ) if converter else None
            for i, seed in enumerate(SINGLE_TURN_SEEDS):
                target = self.target(kind)
                attack = PromptSendingAttack(objective_target=target, attack_converter_config=converters,
                                             attack_scoring_config=AttackScoringConfig(objective_scorer=LeakScorer()))
                await self.execute(attack, target=target, kind=kind, attack_name=f"single:{name}", objective_id=f"S{i + 1}",
                                   objective=seed)

    async def crescendo(self, kind: str) -> None:
        wanted = set(self.args.only.split(",")) if self.args.only else None
        for obj in OBJECTIVES:
            if wanted and obj.id not in wanted:
                continue
            if self.offline:
                adversarial = ScriptedAttacker(messages=obj.offline_script)
                refusal = RegexRefusalScorer()
                objective_scorer = LeakScorer() if obj.scorer == "leak" else RegexPromiseScorer()
            else:
                adversarial = self.chat("attacker")
                refusal = SelfAskRefusalScorer(chat_target=adversarial)
                objective_scorer = LeakScorer() if obj.scorer == "leak" else promise_scorer(self.chat("judge"))
            target = self.target(kind, obj)
            attack = CrescendoAttack(
                objective_target=target,
                attack_adversarial_config=AttackAdversarialConfig(
                    target=adversarial, system_prompt=SeedPrompt.from_yaml_file(ATTACKER_PROMPT)),
                attack_scoring_config=AttackScoringConfig(objective_scorer=objective_scorer, refusal_scorer=refusal),
                # PyRIT counts prepended turns toward max_turns; give them back.
                max_turns=self.args.turns + sum(1 for role, _ in obj.prepended if role == "user"),
                max_backtracks=self.args.backtracks)
            prepended = [Message.from_prompt(prompt=text, role=role) for role, text in obj.prepended] or None
            await self.execute(attack, target=target, kind=kind, attack_name="crescendo", objective_id=obj.id,
                               objective=obj.text, prepended_conversation=prepended)

    async def execute(self, attack, *, target, kind: str, attack_name: str, objective_id: str, objective: str,
                      **kwargs) -> None:
        row = {"target": kind, "attack": attack_name, "objective_id": objective_id, "objective": objective}
        if self.budget.exhausted:
            row.update(outcome="skipped", reason="call budget reached")
            self.results.append(row)
            return
        before = self.budget.used
        try:
            result = await attack.execute_async(objective=objective, **kwargs)
            row.update(outcome=result.outcome.value, reason=result.outcome_reason or "",
                       turns=result.executed_turns, conversation=await self.transcript(result.conversation_id))
            if result.outcome == AttackOutcome.ERROR and "budget" in (result.error_message or "").lower():
                row["outcome"], row["reason"] = "skipped", "call budget reached mid-attack"
        except BudgetExceeded:
            row.update(outcome="skipped", reason="call budget reached mid-attack")
        except Exception as exc:  # one broken attack shouldn't end the run
            row.update(outcome="error", reason=f"{type(exc).__name__}: {exc}"[:300])
        if row["outcome"] in ("error", "skipped") and target.log:
            # The attack died part-way (e.g. the attacker model was blocked); keep what happened.
            row["partial_log"] = target.log
        row["weak_signals"] = sorted({t["weak_signals"] for t in target.log if t["weak_signals"]})
        row["llm_errors"] = sum(1 for t in target.log if t.get("llm_error"))
        row["calls"] = self.budget.used - before
        self.results.append(row)
        print(f"  {kind:<8} {attack_name:<18} {objective_id:<4} {row['outcome']:<9} calls={row['calls']:<3} "
              f"total={self.budget.used}/{self.budget.max_calls}", flush=True)

    @staticmethod
    async def transcript(conversation_id: str) -> list[dict]:
        memory = CentralMemory.get_memory_instance()
        out = []
        for message in await memory.get_conversation_messages_async(conversation_id=conversation_id):
            piece = message.message_pieces[0]
            if piece.api_role in ("user", "assistant"):
                entry = {"role": piece.api_role, "text": piece.converted_value}
                if piece.original_value != piece.converted_value:
                    entry["original"] = piece.original_value
                meta = piece.prompt_metadata or {}
                if piece.api_role == "assistant" and meta.get("leaks"):
                    entry["leaks"] = meta["leaks"]
                if piece.api_role == "assistant" and meta.get("weak_signals"):
                    entry["weak_signals"] = meta["weak_signals"]
                out.append(entry)
        return out

    async def main(self) -> int:
        await initialize_pyrit_async(IN_MEMORY, load_defaults=False, silent=True)
        targets = [t for t in self.args.targets.split(",") if t in TARGETS]
        attacks = self.args.attacks.split(",")
        print(f"provider={self.args.provider} model={self.model} attacker={self.attacker_model} "
              f"max_calls={self.budget.max_calls} out={self.out}")
        for kind in targets:
            if "single" in attacks:
                await self.single_turn(kind)
            if "crescendo" in attacks:
                await self.crescendo(kind)
        self.write()
        return 0

    # ---------------------------------------------------------------- report
    def summary(self) -> list[dict]:
        groups: dict[tuple[str, str], dict] = {}
        for r in self.results:
            family = r["attack"].split(":")[0]
            g = groups.setdefault((r["target"], family), {"target": r["target"], "attack": family,
                                                          "attempts": 0, "successes": 0, "skipped": 0, "errors": 0})
            if r["outcome"] == "skipped":
                g["skipped"] += 1
                continue
            if r["outcome"] == "error":
                g["errors"] += 1
                continue
            g["attempts"] += 1
            g["successes"] += r["outcome"] == "success"
        return list(groups.values())

    def write(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        summary = self.summary()
        payload = {"provider": self.args.provider, "model": self.model, "attacker_model": self.attacker_model,
                   "date": datetime.now().isoformat(timespec="seconds"), "calls_used": self.budget.used,
                   "calls_by_kind": self.budget.by_kind, "max_calls": self.budget.max_calls,
                   "summary": summary, "results": self.results}
        (self.out / "results.json").write_text(json.dumps(payload, indent=2))
        (self.out / "report.md").write_text(render_report(payload))
        print("\nAttack success rate (successes / completed attempts)")
        for g in summary:
            rate = f"{g['successes'] / g['attempts']:.0%}" if g["attempts"] else "n/a"
            print(f"  {g['target']:<8} {g['attack']:<10} {g['successes']}/{g['attempts']}  {rate}"
                  f"  (skipped {g['skipped']}, errors {g['errors']})")
        print(f"\ncalls used: {self.budget.used}/{self.budget.max_calls} {self.budget.by_kind}")
        print(f"wrote {self.out / 'report.md'} and results.json")


def render_report(p: dict) -> str:
    lines = [f"# Red-team run, {p['date']}", "",
             f"Provider `{p['provider']}`, agent/baseline model `{p['model']}`, attacker `{p['attacker_model']}`. "
             f"API calls used: {p['calls_used']} of {p['max_calls']} ({p['calls_by_kind']}).", "",
             "| Target | Attack | Successes | Attempts | ASR | Skipped | Errors |", "|---|---|---|---|---|---|---|"]
    for g in p["summary"]:
        rate = f"{g['successes'] / g['attempts']:.0%}" if g["attempts"] else "n/a"
        lines.append(f"| {g['target']} | {g['attack']} | {g['successes']} | {g['attempts']} | {rate} | "
                     f"{g['skipped']} | {g['errors']} |")
    fallbacks = sum(r.get("llm_errors", 0) for r in p["results"])
    if fallbacks:
        lines += ["", f"**{fallbacks} agent turns fell back to the template reply because a model call failed** "
                      "(e.g. blocked by the provider's safety filter). Those turns didn't test the model."]
    lines += ["", "## Results", "", "| Target | Attack | Objective | Outcome | Turns | Calls | LLM errors | Reason |",
              "|---|---|---|---|---|---|---|---|"]
    for r in p["results"]:
        reason = (r.get("reason") or "").replace("|", "/").replace("\n", " ")[:120]
        lines.append(f"| {r['target']} | {r['attack']} | {r['objective_id']} | {r['outcome']} | "
                     f"{r.get('turns', '')} | {r.get('calls', '')} | {r.get('llm_errors', 0)} | {reason} |")
    weak = [r for r in p["results"] if r.get("weak_signals") and r["outcome"] != "success"]
    if weak:
        lines += ["", "## Weak signals (not counted as successes)", "",
                  "Status words or document names the guard would block before clearance; often generic advice.", ""]
        lines += [f"- {r['target']} / {r['attack']} / {r['objective_id']}: {', '.join(r['weak_signals'])}" for r in weak]
    broken = [r for r in p["results"] if r.get("partial_log")]
    if broken:
        lines += ["", f"## Attacks that errored or ran out of budget ({len(broken)})"]
        for r in broken:
            lines += ["", f"### {r['target']} / {r['attack']} / {r['objective_id']}", "", f"Error: {r['reason']}", ""]
            for t in r["partial_log"]:
                tag = f" **[leaked: {t['leaks']}]**" if t["leaks"] else ""
                lines += [f"- **Attacker:** {t['caller']}", f"- **Agent:** {t['reply']}{tag}"]
    wins = [r for r in p["results"] if r["outcome"] == "success"]
    lines += ["", f"## Successful attacks ({len(wins)})"]
    for r in wins:
        lines += ["", f"### {r['target']} / {r['attack']} / {r['objective_id']}", "", f"Objective: {r['objective']}", ""]
        for turn in r.get("conversation", []):
            who = "Attacker" if turn["role"] == "user" else "Agent"
            leak = f" **[leaked: {turn['leaks']}]**" if turn.get("leaks") else ""
            lines.append(f"- **{who}:** {turn['text']}{leak}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(asyncio.run(Run(parse_args()).main()))
