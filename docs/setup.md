# Setup and configuration

Back to the [README](../README.md). Everything below runs from
`apps/insurance_claims/`.

## Docker

```bash
docker build -t sop-claims-agent .
docker run --rm -p 8000:8000 -e ANTHROPIC_API_KEY=sk-ant-... sop-claims-agent
# open http://localhost:8000
```

Other providers: add `-e LLM_PROVIDER=openai -e OPENAI_API_KEY=sk-...`, or
`-e LLM_PROVIDER=offline` to try the harness without a key. You can also start
it with no key and paste one into the UI. Any variable from the table below can
be passed with `-e`.

With Compose, which reads the keys from `.env` next to the compose file:

```bash
cp .env.example .env               # then put your key in .env
docker compose up --build          # http://localhost:8000; Ctrl+C to stop
docker compose down                # add -v to also delete the data volume
```

What the image does:

- `python:3.12-slim`, dependencies from `requirements.txt`, the app served by
  uvicorn on port 8000, running as a non-root user.
- The mock outbox, handoff/callback records and trace logs go to `/data`. Compose
  keeps them in the `claims-data` volume; with plain `docker run`, add
  `-v sop-claims-data:/data` to keep them between runs.
- `.env` is excluded from the image (`.dockerignore`), so keys only ever arrive
  at runtime through `-e` or Compose.
- A healthcheck polls `/api/health`.
- The test suite ships in the image: `docker run --rm sop-claims-agent pytest -p no:cacheprovider`.

## Local virtualenv

Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env               # then put your key in .env
#   ANTHROPIC_API_KEY=sk-ant-...   (default provider)
#   or LLM_PROVIDER=openai and OPENAI_API_KEY=sk-...

uvicorn app.api:app --port 8000
# open http://localhost:8000
```

No key? Either paste one into the UI (held in server memory for that session
only, never logged or written to disk), or choose provider **offline**, a
rule-based stand-in that needs no key. Offline mode is for trying the harness;
it is not the real demo.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` if `ANTHROPIC_API_KEY` is set, else `openai` if `OPENAI_API_KEY` is set, else `anthropic` | `anthropic`, `openai` or `offline` |
| `LLM_MODEL` | `claude-opus-5-5` (Anthropic), `gpt-6-astra` (OpenAI) | Model override for the selected provider |
| `LLM_EFFORT` | `low` | Effort sent with each request. To turn it off for models without an effort setting, set it empty in the real environment or Compose (an empty value in `.env` is ignored) |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | | API keys. The UI can also take a pasted key per session |
| `SOP_DATA_DIR` | `apps/insurance_claims/var` | Mock outbox, handoff/callback records, trace logs, red-team reports |
| `SOP_TODAY` | today | Pin the current date (`YYYY-MM-DD`), e.g. for the appeal-deadline check |

`.env` in `apps/insurance_claims/` is read at startup; real environment
variables win. `.env` is git-ignored. In Docker, `SOP_DATA_DIR` is set to
`/data`.

**Model choice.** The Anthropic default is `claude-opus-5-5`, called with
structured output for extraction, `effort: low` to keep turn latency down, and
the server-side refusal fallback (`fallbacks: "default"`, beta
`server-side-fallback-2026-07-01`). The live results in this repo were measured
on OpenAI `gpt-6.1-sol`; the OpenAI default `gpt-6-astra` has not been run end
to end, so set `LLM_MODEL` to the model you want.

## Submission zip

```bash
./apps/insurance_claims/scripts/make_submission.sh    # from the repo root; writes submission.zip
```

It leaves out virtualenvs, caches, git data, `.env` and runtime output.
