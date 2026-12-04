from __future__ import annotations

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

try:
    from scripts.openrouter_provider import OpenRouterProvider
    from scripts.proxy_queue import ProxyQueue
    from scripts.rate_budget import AccountBudget, BudgetStore
    from scripts.model_ranker import ModelRanker
    from scripts.maintenance_loop import MaintenanceLoop
    from scripts.trace_recorder import TraceRecorder
except ModuleNotFoundError:
    from openrouter_provider import OpenRouterProvider
    from proxy_queue import ProxyQueue
    from rate_budget import AccountBudget, BudgetStore
    from model_ranker import ModelRanker
    from maintenance_loop import MaintenanceLoop
    from trace_recorder import TraceRecorder


class ProxyState:
    def __init__(self, queue: ProxyQueue, provider: Any, token: str, tokens: set[str] | None = None, budget: "BudgetStore | AccountBudget | None" = None, ranker: "ModelRanker | None" = None, sync_deadline: float = 50.0, tracer: "TraceRecorder | None" = None):
        self.queue = queue
        self.provider = provider
        self.token = token
        self.tokens = {t for t in (tokens or {token}) if t}
        self.budget = budget
        self.ranker = ranker
        self.sync_deadline = sync_deadline
        self.tracer = tracer


def make_handler(state: ProxyState):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if not self._authorised():
                self._send_json({"error": "unauthorised"}, 401)
                return
            path = urlparse(self.path).path
            if path == "/health":
                self._send_json({"ok": True})
                return
            if path in {"/v1/models", "/models"}:
                self._send_json({
                    "object": "list",
                    "data": [
                        {
                            "id": alias,
                            "object": "model",
                            "created": 0,
                            "owned_by": "openrouter-proxy",
                        }
                        for alias in sorted(state.provider.models)
                    ],
                })
                return
            if path.startswith("/queue/status/"):
                request_id = unquote(path.removeprefix("/queue/status/"))
                result = state.queue.request_status(request_id)
                if not result:
                    self._send_json({"error": "not found"}, 404)
                    return
                self._send_json(result)
                return
            if path.startswith("/queue/trace/"):
                request_id = unquote(path.removeprefix("/queue/trace/"))
                qs = parse_qs(urlparse(self.path).query)
                after = int((qs.get("after") or ["-1"])[0])
                if state.tracer is None:
                    self._send_json({"error": "tracing not enabled"}, 404)
                    return
                events = state.tracer.get_events(request_id, after=after)
                self._send_json({"request_id": request_id, "events": events, "count": len(events)})
                return
            if path.startswith("/queue/jobs/"):
                job_id = unquote(path.removeprefix("/queue/jobs/"))
                self._send_json({
                    "job_id": job_id,
                    "summary": state.queue.summary(job_id),
                    "results": state.queue.job_results(job_id),
                    "max_rolling_60s": state.queue.max_rolling_dispatches(job_id),
                })
                return
            if path == "/queue/review":
                qs = parse_qs(urlparse(self.path).query)
                job_id = (qs.get("job_id") or [None])[0]
                limit = int((qs.get("limit") or ["50"])[0])
                items = state.queue.needs_review_items(job_id=job_id, limit=limit)
                self._send_json({"count": len(items), "items": items})
                return
            if path == "/queue/budget":
                if state.budget is not None:
                    self._send_json(state.budget.to_dict())
                else:
                    self._send_json({"error": "no budget configured"}, 404)
                return
            if path == "/queue/models":
                if state.ranker is not None:
                    all_stats = state.ranker.all_stats()
                    all_stats.sort(key=lambda s: s.get("score", 0), reverse=True)
                    self._send_json({"count": len(all_stats), "models": all_stats})
                else:
                    self._send_json({"error": "no ranker configured"}, 404)
                return
            self._send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            if not self._authorised():
                self._send_json({"error": "unauthorised"}, 401)
                return
            path = urlparse(self.path).path
            if path in {"/queue/chat/completions", "/batch/chat/completions"}:
                body = self._read_json()
                request = body.get("request", body)
                job_id = body.get("job_id") or "default"
                task_key = body.get("task_key") or f"task-{int(time.time() * 1000)}"
                stage = body.get("stage") or "chat"
                dedupe_key = body.get("dedupe_key")
                submit = state.queue.submit(
                    job_id=job_id,
                    task_key=task_key,
                    stage=stage,
                    payload={"request": request},
                    dedupe_key=dedupe_key,
                )
                self._send_json({
                    "request_id": submit.request_id,
                    "deduped": submit.deduped,
                    "status_url": f"/queue/status/{submit.request_id}",
                    "job_url": f"/queue/jobs/{job_id}",
                }, 202)
                return
            if path in {"/v1/chat/completions", "/chat/completions", "/live/chat/completions"}:
                if state.queue.remaining_capacity(time.time()) <= 0:
                    self._send_json({"error": "rate limit queue is full; use /queue/chat/completions"}, 429)
                    return
                body = self._read_json()
                wants_stream = body.get("stream") is True
                queued_body = dict(body)
                if wants_stream:
                    queued_body["stream"] = False
                request_id = state.queue.submit(
                    job_id=f"sync-{int(time.time())}",
                    task_key=f"sync-{int(time.time() * 1000)}",
                    stage="sync",
                    payload={"request": queued_body},
                    dedupe_key=f"sync:{time.time_ns()}",
                ).request_id
                state.queue.process_available(provider=state.provider)
                deadline = time.time() + state.sync_deadline
                while True:
                    status = state.queue.request_status(request_id)
                    if status and status["status"] == "completed":
                        if wants_stream:
                            self._send_sse_completion(status["result"])
                        else:
                            self._send_json(status["result"])
                        return
                    if status and status["status"] in ("failed", "needs_review"):
                        self._send_json({"error": status.get("error") or "request failed"}, 502)
                        return
                    if time.time() >= deadline:
                        self._send_json({"error": "deadline exceeded", "request_id": request_id}, 504)
                        return
                    time.sleep(0.2)
                    state.queue.process_available(provider=state.provider)
            if path == "/queue/purge":
                body = self._read_json()
                days = float(body.get("days", 7))
                statuses = tuple(body.get("statuses", ["completed", "failed"]))
                deleted = state.queue.purge_old(older_than_seconds=days * 86400, statuses=statuses)
                self._send_json({"deleted": deleted, "days": days, "statuses": list(statuses)})
                return
            self._send_json({"error": "not found"}, 404)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_sse_completion(self, result: dict[str, Any]) -> None:
            choices = result.get("choices") or []
            first = choices[0] if choices else {}
            message = first.get("message") or {}
            chunk_base = {
                "id": result.get("id", "chatcmpl-proxy"),
                "object": "chat.completion.chunk",
                "created": result.get("created", int(time.time())),
                "model": result.get("model"),
            }
            content_chunk = {
                **chunk_base,
                "choices": [{"index": 0, "delta": message, "finish_reason": None}],
            }
            finish_chunk = {
                **chunk_base,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": first.get("finish_reason") or "stop",
                }],
            }
            events = [content_chunk, finish_chunk]
            body = b"".join(
                f"data: {json.dumps(event, sort_keys=True)}\n\n".encode("utf-8")
                for event in events
            ) + b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorised(self) -> bool:
            if self.path == "/health":
                return True
            auth = self.headers.get("Authorization", "")
            return bool(state.tokens) and any(auth == f"Bearer {t}" for t in state.tokens)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            if not raw:
                return {}
            return json.loads(raw.decode("utf-8"))

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def _make_maintenance_loop(state: ProxyState) -> MaintenanceLoop:
    """Build and return a configured MaintenanceLoop for the given state."""
    loop = MaintenanceLoop()

    def budget_refresh() -> None:
        if state.budget is None:
            return
        info = state.provider.get_account_info()
        state.budget.sync_from_auth_key(info)
        state.queue.rpm_limit = state.budget.rpm_cap

    def dead_letter_log(_state: dict = {"last_count": 0}) -> None:
        review_items = state.queue.needs_review_items(limit=200)
        count = len(review_items)
        if count != _state["last_count"]:
            _state["last_count"] = count
            if count > 0:
                print(f"worker: {count} item(s) in needs_review — check GET /queue/review")

    def purge_old() -> None:
        deleted = state.queue.purge_old(older_than_seconds=7 * 86400)
        if deleted:
            print(f"worker: purged {deleted} old completed/failed rows")

    loop.register("budget_refresh", budget_refresh, interval_seconds=300)
    loop.register("dead_letter_log", dead_letter_log, interval_seconds=10)
    loop.register("purge_old", purge_old, interval_seconds=86400)
    return loop


def worker_loop(state: ProxyState, interval_seconds: float) -> None:
    stop = threading.Event()
    mloop = _make_maintenance_loop(state)
    mthread = threading.Thread(target=mloop.run, args=(stop,), daemon=True)
    mthread.start()

    try:
        while True:
            result = state.queue.process_available(provider=state.provider)
            if result.credit_exhausted:
                print("worker: daily credit exhausted — holding all dispatch until budget refreshes")
            time.sleep(interval_seconds)
    finally:
        stop.set()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the OpenRouter queue proxy service.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "3057")))
    parser.add_argument("--db", type=Path, default=Path(__file__).resolve().parents[1] / "runs/proxy.sqlite3")
    parser.add_argument("--rpm", type=int, default=int(os.environ.get("OPENROUTER_PROXY_RPM", "18")))
    parser.add_argument("--worker-interval", type=float, default=2.0)
    parser.add_argument(
        "--sync-deadline",
        type=float,
        default=float(os.environ.get("PROXY_SYNC_DEADLINE_SECONDS", "50")),
        help="Seconds to wait for a sync /v1/chat/completions request before returning 504 (default 50)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    proxy_token = os.environ.get("OPENROUTER_PROXY_TOKEN", "")
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    token = proxy_token or api_key
    if not token:
        print("OPENROUTER_PROXY_TOKEN and OPENROUTER_API_KEY are not set; authenticated endpoints will reject requests")
    budget = BudgetStore(rpm_cap=args.rpm)
    ranker = ModelRanker(db_path=args.db.with_name("model_rankings.sqlite3"))
    provider = OpenRouterProvider(budget=budget, ranker=ranker)
    try:
        info = provider.get_account_info()
        budget.sync_from_auth_key(info)
        usage = info.get("usage", "?")
        limit = info.get("limit", "?")
        remaining = info.get("limit_remaining", "?")
        print(f"OpenRouter account: usage=${usage} limit=${limit} remaining=${remaining} free_tier={info.get('is_free_tier')} rpm_cap={budget.rpm_cap}")
    except Exception as exc:
        print(f"OpenRouter account info unavailable: {exc}")
    tracer = TraceRecorder(db_path=args.db)
    state = ProxyState(
        queue=ProxyQueue(
            db_path=args.db,
            rpm_limit=budget.rpm_cap,
            chain_resolver=provider.resolve_chain,
            account_budget=budget,
            model_ranker=ranker,
        ),
        provider=provider,
        token=token,
        tokens={proxy_token, api_key},
        budget=budget,
        ranker=ranker,
        sync_deadline=args.sync_deadline,
        tracer=tracer,
    )

    thread = threading.Thread(target=worker_loop, args=(state, args.worker_interval), daemon=True)
    thread.start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"OpenRouter proxy listening on {args.host}:{args.port} rpm={args.rpm}")
    server.serve_forever()


if __name__ == "__main__":
    main()
