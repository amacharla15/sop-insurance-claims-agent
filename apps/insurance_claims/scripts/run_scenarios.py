"""Live scenario evals: run the acceptance and adversarial conversations
against a real model, check the SOP outcome of each, and report pass rates.

    python scripts/run_scenarios.py                         # provider/model from env, all suites
    python scripts/run_scenarios.py --suite adversarial --repeat 5
    python scripts/run_scenarios.py --only 1,7 --judge      # add LLM-as-judge scores
    python scripts/run_scenarios.py --repeat 10 --json results.json
    python scripts/run_scenarios.py --provider offline      # no key, rule-based stand-in

With --repeat 1 every transcript is printed. With --repeat N > 1 only progress
lines are printed, then pass rates per scenario and per check, then the
transcripts of failing runs.

Exit code: 0 if every run passed every check, 1 otherwise, 2 for setup errors.
Judge scores are reported but don't affect the exit code.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config  # noqa: E402
from app.agent import Agent  # noqa: E402
from app.llm.client import LLMError, make_llm  # noqa: E402
from app.tools.data import default_fixtures  # noqa: E402
from app.tools.records import RecordStore  # noqa: E402
from app.tools.runner import Toolbox  # noqa: E402
from app.trace import TraceLogger  # noqa: E402
from evals import judge as judging  # noqa: E402
from evals.runner import format_summary, run_scenario, summarize  # noqa: E402
from evals.scenarios import SUITES  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", choices=config.PROVIDERS, default=config.default_provider())
    parser.add_argument("--model")
    parser.add_argument("--suite", choices=sorted(SUITES), default="all")
    parser.add_argument("--only", help="comma-separated scenario numbers, e.g. 1,5a,A3")
    parser.add_argument("--repeat", type=int, default=1, help="runs per scenario (default 1)")
    parser.add_argument("--show-failures", type=int, default=2, metavar="K",
                        help="failing transcripts to print per scenario when --repeat > 1 (default 2)")
    parser.add_argument("--judge", action="store_true",
                        help="score empathy and groundedness with an LLM judge (same provider and key)")
    parser.add_argument("--json", metavar="PATH", help="also write the results as JSON")
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    if args.judge and args.provider == "offline":
        parser.error("--judge needs a real provider (anthropic or openai)")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model = args.model or config.default_model(args.provider)
    try:
        llm = make_llm(args.provider, model, config.env_api_key(args.provider))
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    judge = judging.Judge(llm) if args.judge else None

    fixtures = default_fixtures()
    root = config.data_dir() / "scenario_runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    agent = Agent(Toolbox(fixtures, RecordStore(root), config.today()),
                  TraceLogger(root, [p["name"] for p in fixtures.policyholders]))
    wanted = {s.strip() for s in args.only.split(",")} if args.only else None
    selected = [s for s in SUITES[args.suite] if not wanted or s.number in wanted]
    if not selected:
        print("error: no scenarios selected", file=sys.stderr)
        return 2
    print(f"provider={args.provider} model={model} suite={args.suite} repeat={args.repeat} "
          f"judge={'on' if judge else 'off'} today={config.today()} traces={root / 'traces'}")

    results = []
    for scenario in selected:
        for run in range(1, args.repeat + 1):
            result = run_scenario(scenario, agent, llm, run, args.repeat)
            if judge:
                result.judge_items = judge.evaluate(scenario, run, result.turns)
            results.append(result)
            if args.repeat == 1:
                print(result.transcript)
            else:
                failed = [c.description for c in result.checks if not c.passed]
                status = "PASS" if result.passed else "FAIL: " + "; ".join(failed)
                print(f"  {scenario.number:>3} run {run}/{args.repeat}  {status}")

    summary = summarize(results)
    print(format_summary(summary, results, args.show_failures, transcripts_shown=args.repeat == 1))
    items = [item for r in results for item in r.judge_items]
    if judge:
        print(judging.format_report(items))

    if args.json:
        payload = {"provider": args.provider, "model": model, "suite": args.suite, "repeat": args.repeat,
                   "today": str(config.today()), "scenarios": summary,
                   "judge": judging.to_json(items) if judge else None}
        Path(args.json).write_text(json.dumps(payload, indent=2))
        print(f"\nwrote {args.json}")
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
