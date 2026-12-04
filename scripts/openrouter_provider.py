from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


class ProviderError(RuntimeError):
    """Structured provider failure so the queue can classify retries without string matching."""

    def __init__(
        self,
        message: str,
        retryable: bool = False,
        status_code: int | None = None,
        retry_after: float | None = None,
    ):
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code
        self.retry_after = retry_after


_RETRYABLE_HTTP_STATUSES = {408, 425, 429, 500, 502, 503, 504}


def _is_retryable_http_error(status_code: int, detail: str = "") -> bool:
    if status_code in _RETRYABLE_HTTP_STATUSES:
        return True
    return status_code == 404 and "no endpoints found for" in detail.lower()


def validate_result(result: dict[str, Any]) -> None:
    """Reject 200-with-error envelopes and empty completions.

    OpenRouter sometimes returns HTTP 200 with either:
      - {"error": {"code": 5xx, "message": "..."}} (upstream error passthrough)
      - choices with empty content (model hiccup)
    """
    if not isinstance(result, dict):
        raise ProviderError("provider result is not a dict", retryable=False)
    if isinstance(result.get("error"), dict):
        envelope = result["error"]
        code = envelope.get("code")
        message = envelope.get("message", "")
        status_code = int(code) if isinstance(code, int) else None
        retryable = status_code in _RETRYABLE_HTTP_STATUSES if status_code else True
        raise ProviderError(
            f"OpenRouter envelope error HTTP {code}: {message}",
            retryable=retryable,
            status_code=status_code,
        )
    if "choices" not in result:
        # Non-chat-completion results (fake test payloads etc.) pass through unchecked.
        return
    choices = result.get("choices")
    if not choices or not isinstance(choices, list):
        raise ProviderError(
            "OpenRouter response missing choices",
            retryable=True,
        )
    first = choices[0] or {}
    message = first.get("message") if isinstance(first, dict) else None
    content = None
    if isinstance(message, dict):
        content = message.get("content")
    if content is None or (isinstance(content, str) and content.strip() == ""):
        raise ProviderError(
            "OpenRouter response missing assistant content",
            retryable=True,
        )


class OpenRouterProvider:
    def __init__(
        self,
        api_key: str | None = None,
        models_path: Path = Path(__file__).resolve().parents[1] / "models.json",
        base_url: str = "https://openrouter.ai/api/v1/chat/completions",
        budget: "Any | None" = None,
        ranker: "Any | None" = None,
    ):
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        self.models_path = Path(models_path)
        self.base_url = base_url
        self.models = json.loads(self.models_path.read_text(encoding="utf-8"))
        self.budget = budget
        self.ranker = ranker

    def __call__(self, payload: dict[str, Any], stage: str) -> dict[str, Any]:
        request_payload = self.map_payload(payload)
        body = json.dumps(request_payload).encode("utf-8")
        request = self._request(body)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                raw = response.read().decode("utf-8")
                if self.budget is not None:
                    self.budget.sync_from_response_headers({
                        k: v for k, v in response.headers.items()
                        if k.startswith("X-RateLimit")
                    })
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            retry_after = self._parse_retry_after(exc.headers.get("Retry-After") if exc.headers else None)
            raise ProviderError(
                f"OpenRouter HTTP {exc.code}: {detail[:800]}",
                retryable=_is_retryable_http_error(exc.code, detail),
                status_code=exc.code,
                retry_after=retry_after,
            ) from exc
        except urllib.error.URLError as exc:
            raise ProviderError(
                f"OpenRouter transport error: {exc}",
                retryable=True,
            ) from exc

        result = json.loads(raw)
        validate_result(result)
        return result

    def map_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Translate one proxy model alias into its OpenRouter model ID."""
        request_payload = dict(payload.get("request", payload))
        alias = request_payload.get("model")
        model_config = self.models.get(alias)
        if not model_config:
            raise ProviderError(f"unknown proxy model alias: {alias}", retryable=False)
        request_payload["model"] = model_config["openrouter_id"]
        return request_payload

    def resolve_chain(self, alias: str, chain_position: int) -> str | None:
        """Return the alias at chain_position, or None if exhausted.

        Delegates to ModelChain (no cooldown skipping here — that's DispatchAttempt's job).
        Kept so server.py can pass provider.resolve_chain as the chain_resolver.
        """
        try:
            from dispatch_attempt import ModelChain
        except ModuleNotFoundError:
            from scripts.dispatch_attempt import ModelChain
        mc = ModelChain.build(alias, self.models, self.ranker, cooldowns={}, position=chain_position)
        return mc.current(now=0.0)

    def get_account_info(self) -> dict[str, Any]:
        """Fetch live key/rate-limit info from GET /api/v1/auth/key.

        Returns the raw data dict from OpenRouter on success.
        Raises ProviderError on failure (non-critical — callers should handle gracefully).
        """
        base = self.base_url.split("/api/v1/")[0]
        req = urllib.request.Request(
            f"{base}/api/v1/auth/key",
            headers={"Authorization": f"Bearer {self.api_key}"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8")).get("data", {})
        except urllib.error.HTTPError as exc:
            raise ProviderError(
                f"account info HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:200]}",
                retryable=False,
                status_code=exc.code,
            ) from exc
        except Exception as exc:
            raise ProviderError(f"account info fetch failed: {exc}", retryable=False) from exc

    def stream_chunks(self, payload: dict[str, Any]):
        request_payload = self.map_payload(payload)
        body = json.dumps(request_payload).encode("utf-8")
        request = self._request(body)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                for line in response:
                    yield line
                    if line.strip() == b"data: [DONE]":
                        break
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ProviderError(
                f"OpenRouter HTTP {exc.code}: {detail[:800]}",
                retryable=_is_retryable_http_error(exc.code, detail),
                status_code=exc.code,
            ) from exc

    def _request(self, body: bytes) -> urllib.request.Request:
        return urllib.request.Request(
            self.base_url,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "HTTP-Referer": "https://example.org",
                "X-Title": "Zo OpenRouter Proxy",
            },
            method="POST",
        )

    @staticmethod
    def _parse_retry_after(header_value: str | None) -> float | None:
        if not header_value:
            return None
        try:
            return float(header_value)
        except ValueError:
            return None

def fake_chat_payload(model: str = "nemotron-free") -> dict[str, Any]:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a concise test responder."},
            {"role": "user", "content": "Reply with exactly: OK"},
        ],
        "max_tokens": 16,
        "temperature": 0,
    }
