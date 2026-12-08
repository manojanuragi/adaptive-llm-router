# Setup & Usage Guide

A step-by-step runbook for getting the Adaptive LLM Router (ALR) running
and actually using it — from a zero-dependency taste test up through a
deployed HTTP API with your own auth, a cloud trace store, and a
scheduled savings benchmark. For the full technical reference (how
routing decisions work, every metric definition, honest limitations),
see [README.md](README.md) — this file is the practical "do this, then
this" path.

---

## 0. Prerequisites

- Python 3.11 or 3.12
- `git`
- Optional, depending on which pieces you want:
  - [Ollama](https://ollama.com) — for real local-model (Tier 1) execution
  - The `claude` CLI ([Claude Code](https://claude.com/claude-code)) — for the default Tier-2 frontier connector
  - Docker + Docker Compose — for containerized deployment
  - A GitHub account with Actions enabled — for the scheduled savings benchmark

---

## 1. Get the code

```bash
git clone https://github.com/manojanuragi/adaptive-llm-router.git
cd adaptive-llm-router
python3 -m venv .venv && source .venv/bin/activate
```

On a Mac, don't put it in `~/Documents` or `~/Desktop` if iCloud syncs them:
iCloud can offload the `.venv` files, and everything then runs very slowly.

## 2. Zero-dependency taste test (no execution, just routing decisions)

```bash
pip install pyyaml
python3 demo.py
```

This prints, for a handful of sample tasks, which tier (tool / local /
frontier) the router picks and why — no API keys, no servers, nothing
else installed.

## 3. Run the test suite

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

No network, credentials or Docker required. Three tests auto-skip if
Redis/Postgres aren't reachable (see README "Testing the autoscaling
path" if you want to run those too).

## 4. Choose how to authenticate the frontier tier (Claude)

You need **one** of these three. None are baked into the repo — every
user configures their own.

| Option | Setup | Billed against |
|---|---|---|
| **A. Interactive CLI** (simplest, for your own machine) | Run `claude login` once. Nothing else to configure. | Your Claude Pro/Max subscription |
| **B. Headless CLI** (for servers/containers/CI with no interactive session) | Run `claude setup-token` once (needs an interactive login the first time), then set the printed value as `CLAUDE_CODE_OAUTH_TOKEN` wherever the app runs. | Your Claude Pro/Max subscription |
| **C. Raw API key** (optional alternative to A/B) | Set `ALR_FRONTIER_TRANSPORT=api` and `ANTHROPIC_API_KEY=sk-ant-...` | Metered Anthropic API usage |

**Never paste a token, key, or connection string into a chat with an AI
assistant or commit it to git** — treat all three the same way you'd
treat a password.

Pick A if you're just trying this out locally. Pick B or C only once
you're deploying somewhere headless (Docker, a server, GitHub Actions).
Use C for anything that serves other people: Pro/Max logins are meant for
individual use.

## 5. (Optional) Set up a local model for Tier 1

Most tasks go to Claude Haiku, so this is needed only for `--privacy restricted`
tasks and as a fallback when Claude can't be reached.

```bash
# install Ollama: https://ollama.com
ollama pull llama3.2:3b     # or any model you prefer
# if you pick a different model, edit alr/config/models.yaml ->
# models.local-coder.model_name to match
```

Without Ollama running, local-tier tasks go to Claude Haiku instead.
Tasks marked `privacy=restricted` never do; they return `success=False`.

## 6. Run the full pipeline with real execution

```bash
python3 pipeline_demo.py
```

This runs a few real tasks end-to-end (analyze → route → execute →
validate → escalate → trace) using whatever you configured in step 4/5,
and prints a rollup of cost, success rate, and (new) per-caller usage.

## 7. Route your own tasks (the actual day-to-day tool)

`demo.py` and `pipeline_demo.py` only illustrate the router with a fixed
set of example tasks. To actually use ALR for your own real, ad-hoc work
from the terminal, use `alr_cli.py` instead:

```bash
python3 alr_cli.py "list tools"            # everything that needs no model
python3 alr_cli.py "what is 15% of 240"
python3 alr_cli.py "git status"
python3 alr_cli.py "Summarize this incident: connection pool exhausted under load"
echo "some task text" | python3 alr_cli.py

# Attach a file (sent in full; only long logs are shortened before a
# frontier call):
python3 alr_cli.py "Summarize the errors in this log" --context-file server.log

# Flag risk/privacy like any other TaskEnvelope:
python3 alr_cli.py "Investigate this incident" --risk high
python3 alr_cli.py "Extract emails from this ticket" --privacy restricted
```

Each run prints the routing decision, the output, and that response's
own cost/savings numbers, and records to the trace store just like a
real `/execute` call would — so `GET /metrics` (or
`pipeline.trace_store.summary_metrics()`) accumulates real usage across
repeated runs of this script, not synthetic demo data. Point `DATABASE_URL`
at your Neon instance (step 11) first if you want that history to persist
in the cloud rather than a local SQLite file.

## 8. Run the HTTP API

```bash
pip install -r requirements.txt

# Required — comma-separated keys, optionally labeled key:identity for
# per-caller usage tracking (see step 10):
export ALR_API_KEYS="$(openssl rand -hex 32)"

# Optional: let API callers use the git, file, system and test tools here
export ALR_API_WORKSPACE_TOOLS=1

uvicorn alr.api:app --reload
```

To skip auth on your own machine, leave `ALR_API_KEYS` unset and set
`ALR_ALLOW_NO_AUTH=1`.

**The app will refuse to start** without API keys, or if it has a cloud-capable model
registered (the default config always does) but no usable Claude
credential from step 4. That's intentional; the error says which one is
missing.

## 9. Use the API

```bash
# Dry run — routing decision only, no execution
curl -X POST localhost:8000/route -H 'Content-Type: application/json' \
  -H "x-api-key: $ALR_API_KEYS" \
  -d '{"task": "git status"}'

# Full execution
curl -X POST localhost:8000/execute -H 'Content-Type: application/json' \
  -H "x-api-key: $ALR_API_KEYS" \
  -d '{"task": "Summarize these logs"}'

# Metrics
curl localhost:8000/metrics -H "x-api-key: $ALR_API_KEYS"        # cheap rollup
curl localhost:8000/metrics/full -H "x-api-key: $ALR_API_KEYS"   # full evaluation metric set
```

## 10. (Optional) Give each caller their own identity

If more than one person/service will call your deployment, label each
key instead of sharing one:

```bash
export ALR_API_KEYS="key-for-alice:alice,key-for-bob:bob"
```

Every response from `/execute` now includes `caller_id`, and
`GET /metrics` / `/metrics/full` include a `usage_by_caller` breakdown —
requests, cost, and cost saved per person. The label is never a secret
(it's just shown in your own trace data) — the raw key itself is never
logged or returned.

## 11. (Optional) Move the trace store to the cloud

By default every task/cost/savings/caller record lives in a local SQLite
file (`alr_traces.db`). To make it persistent and visible from anywhere,
without any code change:

1. Sign up at [neon.com](https://neon.com) (permanent free tier, no
   credit card) and create a project.
2. Copy its connection string. **Set it as an environment variable in
   your own terminal — never paste it into a chat:**
   ```bash
   export DATABASE_URL="postgresql://...your-neon-connection-string..."
   ```
3. Run the app as usual — `psycopg` is already in
   `requirements.txt`. Verify it actually switched backends:
   ```bash
   python3 -c "from alr.tracing import build_trace_store; print(type(build_trace_store()).__name__)"
   # -> PostgresTraceStore  (not TraceStore, which means it's still SQLite)
   ```

## 12. (Optional) Deploy with Docker

```bash
cp .env.example .env
# edit .env: set ALR_API_KEYS (openssl rand -hex 32) and ANTHROPIC_API_KEY

docker compose up -d --build
docker compose exec ollama ollama pull llama3.2:3b   # once

curl localhost:8000/health
curl localhost:8000/ready
```

The port is reachable from this machine only. To go public, point a domain
at the server and add HTTPS:

```bash
ALR_DOMAIN=alr.example.com docker compose \
  -f docker-compose.yml -f docker-compose.tls.yml up -d --build
```

Each caller can spend up to `ALR_DAILY_BUDGET_USD` (default 5) per day. Set
your real prices in `alr/config/models.yaml` so the cap is accurate, and a
spending limit in your Anthropic account as a backstop.

See README "Deploying it" and "Autoscaling" for multi-replica setup
(Postgres + Redis shared across replicas) and Kubernetes manifests.

## 13. (Optional) Enable the scheduled savings benchmark

Runs a tiny fixed task set every 6 hours and commits the cost/token
savings numbers to `benchmarks/history/` in this repo. That is about 4 Claude
calls a day; change the `cron` line in the workflow to run it less often.

1. Push this repo (including `.github/workflows/benchmark.yml`) to
   GitHub — a workflow that only exists locally doesn't run.
2. Add **one** of these as a repository secret (Settings → Secrets and
   variables → Actions):
   - `CLAUDE_CODE_OAUTH_TOKEN` (recommended — from `claude setup-token`,
     billed against your subscription), or
   - `ANTHROPIC_API_KEY` (billed as API usage)
3. Trigger it once manually to confirm it works: Actions tab →
   "Scheduled Savings Benchmark" → **Run workflow**.

If the final `git push` step in that workflow fails with a permissions
error, check Settings → Actions → General → **Workflow permissions** is
set to "Read and write permissions."

## 14. (Optional) Use ALR as a tool inside Claude

With the `.venv` from step 1 and `requirements.txt` installed, open this
project in Claude Code and approve the `alr` server from `.mcp.json`. Claude
can then hand single, self-contained sub-tasks to the router. It can't route
a whole Claude session: ALR answers one prompt at a time, without tools.

To use it from other projects:

```bash
claude mcp add alr -- "$PWD/.venv/bin/python" "$PWD/alr_mcp_server.py"
```

## 15. (Optional) Train the router on real results

With Ollama running and step 4 done:

```bash
python3 training/label_outcomes.py --limit 10   # 10 Claude calls
python3 training/label_outcomes.py              # the rest of the 312
python3 training/label_outcomes.py --report

pip install scikit-learn
python3 training/train_router.py                # evaluates, then updates the model
```

Each result is saved to `training/data/outcomes.jsonl` as it is graded, so
you can stop and rerun the same command to continue. After 4 failures in a
row (usually a Claude usage limit or an expired login) the script stops by
itself. The full run can take hours on a laptop; on a Mac, start it with
`caffeinate -i` to prevent idle sleep. Wait for a few hundred labels before retraining.

---

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| App refuses to start: "ALR_API_KEYS is not set" or "placeholder key" | Set real keys (step 8), or `ALR_ALLOW_NO_AUTH=1` on your own machine. |
| "tool 'git_status' is disabled by policy" | Workspace tools are off over HTTP. Set `ALR_API_WORKSPACE_TOOLS=1` if every key holder may read that folder. |
| `unknown option '--restricted'` | The `claude` CLI is too old. Update it (needs Node 22 or later). |
| 429 "Daily budget reached" | The caller hit `ALR_DAILY_BUDGET_USD`; it resets at 00:00 UTC. |
| App refuses to start with "No frontier auth configured" | Finish step 4 — no Claude credential is usable for the resolved transport. |
| Everything goes to Claude with "local model unavailable" | Ollama isn't running, the model isn't pulled, or `OLLAMA_URL` is wrong. |
| `claude CLI reported an error (HTTP 401): ... OAuth access token is invalid` / `Invalid bearer token` | The `CLAUDE_CODE_OAUTH_TOKEN` is wrong, stale, or corrupted in transit (check for an embedded newline/whitespace from copy-paste — `[[ "$CLAUDE_CODE_OAUTH_TOKEN" == *[[:space:]]* ]] && echo "has whitespace"`). Mint a fresh one with `claude setup-token`. |
| `/execute` always returns `caller_id: "anonymous"` | `ALR_API_KEYS` isn't set, or the key you're sending doesn't match one you configured. |
| Scheduled benchmark workflow doesn't appear under the Actions tab | It exists locally but hasn't been pushed to GitHub yet — see step 13.1. |

## Where to go next

- [README.md](README.md) — full technical reference: how routing
  decisions are made, every evaluation metric's precise definition,
  honest limitations, and the Kubernetes/autoscaling path.
- `benchmarks/compare_direct_vs_router.py` — a reproducible cost +
  accuracy comparison: calling Claude directly vs. routing through ALR.
