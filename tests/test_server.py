import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts.openrouter_provider import OpenRouterProvider, ProviderError


class ServerModelTests(unittest.TestCase):
    def test_models_config_exposes_nemotron_alias(self):
        models = json.loads((Path(__file__).resolve().parents[1] / "models.json").read_text())

        self.assertIn("nemotron-free", models)
        self.assertEqual(
            models["nemotron-free"]["openrouter_id"],
            models["classification-free"]["openrouter_id"],
        )

    @patch("urllib.request.urlopen")
    def test_provider_resolves_proxy_alias_before_upstream_call(self, mock_urlopen):
        response = MagicMock()
        response.read.return_value = json.dumps({
            "choices": [{"message": {"content": "ok"}}],
        }).encode()
        response.headers.items.return_value = []
        mock_urlopen.return_value.__enter__.return_value = response

        provider = OpenRouterProvider(api_key="test-key")
        provider({"request": {"model": "chat-free", "messages": []}}, "sync")

        request = mock_urlopen.call_args[0][0]
        sent_payload = json.loads(request.data.decode())
        self.assertEqual(
            sent_payload["model"],
            provider.models["chat-free"]["openrouter_id"],
        )

    @patch("urllib.request.urlopen")
    def test_removed_model_endpoint_is_retryable(self, mock_urlopen):
        mock_urlopen.side_effect = urllib.error.HTTPError(
            url="https://openrouter.ai/api/v1/chat/completions",
            code=404,
            msg="Not Found",
            hdrs={},
            fp=MagicMock(read=lambda: b'{"error":{"message":"No endpoints found for vendor/removed:free."}}'),
        )

        provider = OpenRouterProvider(api_key="test-key")
        with self.assertRaises(ProviderError) as raised:
            provider({"request": {"model": "chat-free", "messages": []}}, "sync")

        self.assertTrue(raised.exception.retryable)

    @patch("urllib.request.urlopen")
    def test_unrelated_404_remains_terminal(self, mock_urlopen):
        mock_urlopen.side_effect = urllib.error.HTTPError(
            url="https://openrouter.ai/api/v1/chat/completions",
            code=404,
            msg="Not Found",
            hdrs={},
            fp=MagicMock(read=lambda: b'{"error":{"message":"Not found"}}'),
        )

        provider = OpenRouterProvider(api_key="test-key")
        with self.assertRaises(ProviderError) as raised:
            provider({"request": {"model": "chat-free", "messages": []}}, "sync")

        self.assertFalse(raised.exception.retryable)


if __name__ == "__main__":
    unittest.main()
