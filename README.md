# OpenRouter Proxy — Public Edition

A Python HTTP proxy that routes model aliases to OpenRouter models using fallback chains, observed reliability and rate-budget controls. It supports interactive chat and queued work that clients collect later.

## Features

- OpenAI-compatible chat and model-list endpoints.
- Synchronous requests with bounded waiting and queued retries.
- Submit-and-collect jobs for asynchronous clients.
- Retry classification, cooldowns and candidate fallback.
- Reliability ranking from observed model outcomes.
- SQLite-backed queue state and trace events.
- Structured-output validation and restricted fixture tools.
- Catalog-driven model-alias generation.

## Request flow

A client submits a model alias. The provider resolves its candidate chain, the queue dispatches within the local rate budget, and failures feed retry and fallback decisions. Successful responses retain the upstream model identity. Trace records support investigation of the request lifecycle.

Streaming requests use a completed buffered answer after retry handling. Upstream availability, model capabilities and free-model eligibility depend on OpenRouter. The included catalog is a dated snapshot and should be reviewed before use.

## Quick start

Use Python 3.10 or newer. The runtime uses the standard library.

    python3 -m venv .venv
    . .venv/bin/activate
    export OPENROUTER_API_KEY=<your-upstream-key>
    export OPENROUTER_PROXY_TOKEN=<your-local-client-token>
    python3 -m scripts.server --host 127.0.0.1 --port 3057

Use a distinct random proxy token. Client requests carry Authorization: Bearer <your-local-client-token>. By default, the service also accepts the upstream key as a client credential, so keep both private.

    curl http://127.0.0.1:3057/v1/chat/completions \
      -H "Authorization: Bearer <your-local-client-token>" \
      -H "Content-Type: application/json" \
      -d '{"model":"chat-free","messages":[{"role":"user","content":"Explain retry backoff."}]}'

## API

| Endpoint | Purpose |
| --- | --- |
| GET /v1/models | Available proxy aliases |
| POST /v1/chat/completions | Bounded synchronous chat |
| POST /queue/chat/completions | Submit a queued request |
| GET /queue/status/<request_id> | Collect status or result |
| GET /queue/models | Inspect observed routing statistics |
| GET /queue/budget | Inspect locally tracked account budget |
| GET /queue/trace/<request_id> | Inspect request events |

The /live/chat/completions and /batch/chat/completions aliases support the synchronous and queued flows respectively. The health route is /health.

## Configuration and storage

models.json defines aliases and fallbacks. free-models-catalog.json is the input snapshot for python3 scripts/build_models_config.py. Review catalog entries and their current upstream availability before regeneration.

Use --db to choose queue storage, --rpm to set local dispatch rate, and --sync-deadline to change the synchronous wait. Runtime databases default to runs/. Keep that directory private because queued requests and traces can contain prompts and responses.

## Code map

scripts/server.py provides HTTP transport and the worker loop. proxy_queue.py stores and schedules requests. openrouter_provider.py handles upstream calls. model_ranker.py, rate_budget.py and maintenance_loop.py manage dispatch policy. trace_recorder.py records events. validators.py checks structured responses.

## Tests

    python3 -m pip install -r requirements-dev.txt
    python3 -m pytest -q

The suite exercises local routing, failure handling, persistence, budgets, validation and HTTP behavior with fixtures. It does not require live model calls.

## Deployment

Start with the loopback binding shown above. For remote clients, use your own HTTPS reverse proxy and access controls. Model snapshots and runtime settings belong to the operator.

## Hosting and database options

The proxy can run independently of Zo on a Python host. Provide your own OpenRouter API key and client authentication token. Its queue, ranking and trace stores use local SQLite files, so the host needs persistent writable storage.

For a hosting platform with ephemeral filesystems, arrange persistent storage or provision a hosted database and adapt the SQLite storage implementations in proxy_queue.py, model_ranker.py and trace_recorder.py. Connecting a hosted database requires changes to these adapters and their transaction handling.
