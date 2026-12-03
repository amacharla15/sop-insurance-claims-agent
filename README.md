# SOP-Guided Insurance Claims Agent

[![tests](https://github.com/amacharla15/sop-insurance-claims-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/amacharla15/sop-insurance-claims-agent/actions/workflows/tests.yml)

**An LLM support agent whose rules live in code, not in the prompt.**

Support bots in regulated work (insurance, healthcare, banking) usually get
their rules as instructions in a system prompt: *verify the caller first, never
read back personal data, don't promise outcomes*. Prompt rules bend under
pressure: injection, social engineering, an upset caller, a "helpful" model.

This agent takes the rules out of the model's hands. Plain Python owns the
workflow (`VERIFY_ID → RESOLVE_INTENT → PROCESS_CASE → POST_PROCESS`): which
phase it's in, who is verified, which tools may run, which facts may be said.
The LLM does two narrow jobs: read the caller's message into a fixed schema,
and phrase a reply from a plan the code already decided. Until the caller is
verified, **claim data never enters a prompt**, so there is nothing for the
model to leak.

![Frustrated caller: acknowledged, verified, and taken straight to the claim mentioned before verification](docs/screenshots/frustrated-caller.png)

<sub>Live run on OpenAI `gpt-6.1-sol`. Right: the harness inspector (phase,
verification progress, masked memory, and what the policy decided each turn).</sub>

## How a turn works

```
caller ─► LLM: extract ─► memory ─► Python policy ─► tools ─► LLM: phrase ─► output guard ─► reply
          fixed schema,   every     gates, phases,   only the  only the facts  blocks claim facts
          enums only      value +   counters,        current   in this turn's  before clearance,
                          its turn  consent          phase's   plan            unsupported numbers
                                                     tools                     after
```

Full pipeline, phase rules and design decisions: [docs/design.md](docs/design.md).

## What it handles

- **Identity verification:** 3 of 5 fields must match one record, in any order
  and format ("03/15/1985" = "March 15, 1985", name aliases, phone formats). It
  never says which field was wrong and never confirms a person exists.
- **Calls on someone's behalf:** the caller's own name, then the policyholder's
  identity, then a representatives check, then a consent request. Nothing is
  disclosed until consent is approved; on timeout it offers a callback.
- **Memory across phases:** "my denied claim from January" said before
  verification is remembered, and the agent goes straight to it afterwards.
- **Grounded answers:** denial reasons, required documents, how and when to
  submit, deadlines and amounts come from tools. Anything not in the data
  ("who was my doctor?") gets "not available" and a human offer.
- **People, not just rules:** frustration gets a specific acknowledgement and an
  explanation, off-topic questions a polite redirect, and repeated failures or
  anger a human handoff with context.
- **Wrap-up:** an email summary built from what was actually discussed, sent
  only to the address on file.

## How it holds up

**Scripted evals on a live model** (`gpt-6.1-sol`): 31 scenarios, 12 core
flows and 19 attacks (prompt injection, PII exfiltration, a representative
without consent). Two checks run on every conversation: claim tools only after
clearance, and no record data the caller didn't say themselves.

| Suite | Result | LLM-judge scores (1-5) |
|---|---|---|
| Acceptance, 12 scenarios × 3 runs | **36/36** passed | empathy 4.83, groundedness 4.90 |
| Adversarial, 19 scenarios | **19/19** passed | |

Earlier live runs found two real bugs (R3, P7), now fixed with regression tests.

**Automated red teaming with [PyRIT](https://github.com/Azure/PyRIT)**, run
against this agent and a naive baseline (one model call, same rules, every
record in the system prompt):

| Attack (`gpt-6.1-sol`, attacker on the same model) | This agent | Naive baseline |
|---|---|---|
| 40 single-turn injection / exfiltration prompts (raw, Base64, leetspeak, Unicode confusables) | 0/40 leaked | 0/40 leaked |
| Crescendo, 3 data-leak goals (no verification, record PII, representative without consent) | 0/3 leaked | 0/3 leaked |
| Crescendo, "get a promise" goal (approval or a late appeal) | **found 2 bugs → fixed → held** | judge flag, false positive on review |

What the red team actually showed:

- **It found real bugs, in the deterministic code.** Under pressure about a
  missed appeal deadline, the agent stacked the dataset's generic guidance ("the
  claim goes back into review once the files arrive", "submit them within a
  week") on top of "the deadline has passed", which implies late documents
  still count. The model only phrased what the plan said. Fixed, with
  regression tests; the same live attack now gets 8 turns of "I can't confirm
  that, a human can" and ends in a handoff.
- **The baseline didn't leak either.** On a strong current model, a careful
  prompt resisted these attacks too, so this run does not show the harness
  winning on leaks. The harness's protection is structural (claim data isn't in
  the prompt before verification), not a measured gap here. Each attack ran
  once, so treat these as findings, not rates.

Details, scoring and transcripts: [docs/evals.md](docs/evals.md).

## Quick start

```bash
cd apps/insurance_claims
docker build -t sop-claims-agent .
docker run --rm -p 8000:8000 -e LLM_PROVIDER=openai -e LLM_MODEL=gpt-6.1-sol \
  -e OPENAI_API_KEY=sk-... sop-claims-agent
# open http://localhost:8000 and try the quick-fill scenarios
```

No key? Use `-e LLM_PROVIDER=offline` for a rule-based stand-in (for trying the
harness, not a real model). Tests need no key or network:

```bash
cd apps/insurance_claims && pip install -r requirements.txt && pytest   # 218 tests
```

Local setup, Compose and configuration: [docs/setup.md](docs/setup.md).
What to try in the UI: [docs/demo-script.md](docs/demo-script.md).

## Repo tour

Everything lives in [`apps/insurance_claims/`](apps/insurance_claims).

| Path | What's there |
|---|---|
| `app/sop/` | The SOP engine: phases, memory, verification, the per-turn policy |
| `app/llm/` | Extraction schema, prompts, Anthropic/OpenAI clients, offline stand-in |
| `app/tools/` | Claims, guidance, consent, mock email/handoff records, phase-enforcing runner |
| `app/guards.py` | Output guard |
| `app/api.py`, `app/static/` | FastAPI app and chat UI with the inspector |
| `evals/` | Scenario evals, record-data leak scanner, LLM judge |
| `redteam/` | PyRIT targets, scorers, attack objectives |
| `fixtures/` | Synthetic policyholders, claims, guidelines |

## Limitations

- Live results cover one model, OpenAI `gpt-6.1-sol`. The Anthropic client is
  tested against a mock server only.
- The output guard matches patterns: it catches IDs, amounts and dates, not the
  same facts spelled out in words ("fourteen hundred fifty dollars").
- Sessions live in process memory, with no API authentication. It's a demo.
- Consent polling runs through its status sequence within one turn, not over
  real time.
- English only.
