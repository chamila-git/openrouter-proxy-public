"""Deterministic response validators for the soak test runner."""
from __future__ import annotations

import json
from typing import Any


class ValidationError(Exception):
    pass


def validate(kind: str, config: dict[str, Any], response: Any) -> None:
    """Run a validator. Raises ValidationError on failure."""
    if kind == "always_pass":
        return
    if kind == "expect_error":
        # response should be an error dict (non-200)
        if isinstance(response, dict) and ("error" in response):
            return
        raise ValidationError(f"expected an error response but got: {response!r:.200}")
    if kind == "contains_any":
        # response is the content string from choices[0].message.content
        content = _extract_content(response)
        words = config.get("words") or []
        if not any(w.lower() in content.lower() for w in words):
            raise ValidationError(
                f"response does not contain any of {words!r}: {content[:200]!r}"
            )
        return
    if kind == "json_keys":
        content = _extract_content(response)
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValidationError(f"response is not valid JSON: {exc}") from exc
        required_keys = config.get("required_keys") or []
        missing = [k for k in required_keys if k not in parsed]
        if missing:
            raise ValidationError(f"JSON response missing required keys: {missing}")
        allowed_values = config.get("allowed_values") or {}
        for key, allowed in allowed_values.items():
            if key in parsed and parsed[key] not in allowed:
                raise ValidationError(
                    f"JSON key {key!r} has disallowed value {parsed[key]!r}; allowed: {allowed}"
                )
        return
    if kind == "tool_call_structure":
        # Validate that the response includes a tool_calls array with the expected function name.
        if isinstance(response, dict):
            choices = response.get("choices") or []
        else:
            raise ValidationError("expected dict response for tool_call_structure")
        if not choices:
            raise ValidationError("no choices in response")
        message = (choices[0] or {}).get("message") or {}
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            raise ValidationError("no tool_calls in response message")
        expected_name = config.get("function_name")
        if expected_name:
            names = [tc.get("function", {}).get("name") for tc in tool_calls]
            if expected_name not in names:
                raise ValidationError(
                    f"expected tool call {expected_name!r} but got {names}"
                )
        return
    raise ValidationError(f"unknown validator kind: {kind!r}")


def _extract_content(response: Any) -> str:
    """Extract the assistant text content from a chat completion response dict."""
    if isinstance(response, str):
        return response
    if not isinstance(response, dict):
        raise ValidationError(f"unexpected response type: {type(response)}")
    choices = response.get("choices") or []
    if not choices:
        raise ValidationError("response has no choices")
    first = choices[0] or {}
    message = first.get("message") or {}
    content = message.get("content")
    if content is None:
        raise ValidationError("response message has no content")
    return str(content)
