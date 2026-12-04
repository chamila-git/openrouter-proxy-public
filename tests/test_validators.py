"""Tests for validators.py and fixture_tool.py."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from scripts.validators import validate, ValidationError
from scripts.fixture_tool import read_fixture_file, execute_tool_call, FixtureToolError


# ---------------------------------------------------------------------------
# Validator tests
# ---------------------------------------------------------------------------

def _chat_response(content: str) -> dict:
    return {"choices": [{"message": {"content": content, "role": "assistant"}, "finish_reason": "stop"}]}


def _error_response(msg: str = "bad request") -> dict:
    return {"error": msg}


class AlwaysPassTests(unittest.TestCase):
    def test_always_pass_passes_anything(self):
        validate("always_pass", {}, _chat_response("hello"))
        validate("always_pass", {}, _error_response())
        validate("always_pass", {}, None)


class ExpectErrorTests(unittest.TestCase):
    def test_error_response_passes(self):
        validate("expect_error", {}, _error_response("unknown model"))

    def test_success_response_fails(self):
        with self.assertRaises(ValidationError):
            validate("expect_error", {}, _chat_response("hello"))


class ContainsAnyTests(unittest.TestCase):
    def test_matching_word_passes(self):
        validate("contains_any", {"words": ["hello", "world"]}, _chat_response("hello there"))

    def test_case_insensitive(self):
        validate("contains_any", {"words": ["HELLO"]}, _chat_response("Hello world"))

    def test_no_match_fails(self):
        with self.assertRaises(ValidationError):
            validate("contains_any", {"words": ["missing"]}, _chat_response("something else"))

    def test_empty_words_fails(self):
        with self.assertRaises(ValidationError):
            validate("contains_any", {"words": []}, _chat_response("hello"))


class JsonKeysTests(unittest.TestCase):
    def test_valid_json_with_required_keys_passes(self):
        content = '{"sentiment": "positive", "confidence": 0.9}'
        validate("json_keys", {"required_keys": ["sentiment", "confidence"]}, _chat_response(content))

    def test_missing_key_fails(self):
        content = '{"sentiment": "positive"}'
        with self.assertRaises(ValidationError):
            validate("json_keys", {"required_keys": ["sentiment", "confidence"]}, _chat_response(content))

    def test_invalid_json_fails(self):
        with self.assertRaises(ValidationError):
            validate("json_keys", {"required_keys": ["key"]}, _chat_response("not json"))

    def test_allowed_values_pass(self):
        content = '{"sentiment": "positive", "confidence": 0.9}'
        validate(
            "json_keys",
            {"required_keys": ["sentiment"], "allowed_values": {"sentiment": ["positive", "negative", "neutral"]}},
            _chat_response(content),
        )

    def test_disallowed_value_fails(self):
        content = '{"sentiment": "unknown"}'
        with self.assertRaises(ValidationError):
            validate(
                "json_keys",
                {"required_keys": ["sentiment"], "allowed_values": {"sentiment": ["positive", "negative", "neutral"]}},
                _chat_response(content),
            )


class ToolCallStructureTests(unittest.TestCase):
    def _tool_response(self, name: str) -> dict:
        return {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": name, "arguments": "{}"},
                    }],
                },
                "finish_reason": "tool_calls",
            }]
        }

    def test_valid_tool_call_passes(self):
        validate("tool_call_structure", {"function_name": "read_fixture_file"}, self._tool_response("read_fixture_file"))

    def test_wrong_function_name_fails(self):
        with self.assertRaises(ValidationError):
            validate("tool_call_structure", {"function_name": "read_fixture_file"}, self._tool_response("other_tool"))

    def test_no_tool_calls_fails(self):
        resp = {"choices": [{"message": {"content": "no tools here"}, "finish_reason": "stop"}]}
        with self.assertRaises(ValidationError):
            validate("tool_call_structure", {"function_name": "read_fixture_file"}, resp)

    def test_no_choices_fails(self):
        with self.assertRaises(ValidationError):
            validate("tool_call_structure", {}, {"choices": []})

    def test_any_tool_call_passes_without_function_name(self):
        validate("tool_call_structure", {}, self._tool_response("any_tool"))


class UnknownValidatorTests(unittest.TestCase):
    def test_unknown_kind_raises(self):
        with self.assertRaises(ValidationError):
            validate("nonexistent_kind", {}, _chat_response("hello"))


# ---------------------------------------------------------------------------
# Fixture tool tests
# ---------------------------------------------------------------------------

class FixtureToolTests(unittest.TestCase):
    _FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

    def test_read_existing_fixture(self):
        content = read_fixture_file("sample.txt")
        self.assertIsInstance(content, str)
        self.assertGreater(len(content), 0)

    def test_nonexistent_file_raises(self):
        with self.assertRaises(FixtureToolError):
            read_fixture_file("does_not_exist.txt")

    def test_path_traversal_double_dot_rejected(self):
        with self.assertRaises(FixtureToolError):
            read_fixture_file("../server.py")

    def test_path_traversal_embedded_double_dot_rejected(self):
        with self.assertRaises(FixtureToolError):
            read_fixture_file("fixtures/../../scripts/server.py")

    def test_absolute_path_rejected(self):
        # Absolute paths contain ".." implicitly or explicitly; but let's test
        # a path that would try to escape via resolved symlinks.
        # We test a path that after resolution is outside fixtures/.
        with self.assertRaises(FixtureToolError):
            read_fixture_file("/etc/passwd")

    def test_empty_path_raises(self):
        with self.assertRaises(FixtureToolError):
            read_fixture_file("")

    def test_execute_tool_call_allowlisted(self):
        result = execute_tool_call("read_fixture_file", {"path": "sample.txt"})
        self.assertIsInstance(result, str)

    def test_execute_tool_call_disallowed_tool_raises(self):
        with self.assertRaises(FixtureToolError):
            execute_tool_call("bash", {"command": "ls"})

    def test_execute_tool_call_write_rejected(self):
        with self.assertRaises(FixtureToolError):
            execute_tool_call("write_file", {"path": "x.txt", "content": "evil"})

    def test_execute_tool_call_network_rejected(self):
        with self.assertRaises(FixtureToolError):
            execute_tool_call("http_get", {"url": "http://example.com"})

    def test_non_string_path_raises(self):
        with self.assertRaises(FixtureToolError):
            read_fixture_file(None)  # type: ignore


if __name__ == "__main__":
    unittest.main()
