from __future__ import annotations

import json

from openrouter_provider import OpenRouterProvider, fake_chat_payload


def main() -> None:
    provider = OpenRouterProvider()
    result = provider({"request": fake_chat_payload()}, "smoke")
    message = result.get("choices", [{}])[0].get("message", {})
    print(json.dumps({
        "model_alias": "nemotron-free",
        "returned_model": result.get("model"),
        "content": message.get("content"),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
