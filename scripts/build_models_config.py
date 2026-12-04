from __future__ import annotations

import json
from pathlib import Path
from typing import Any


CATALOG_PATH = Path(__file__).resolve().parents[1] / "free-models-catalog.json"
MODELS_PATH = Path(__file__).resolve().parents[1] / "models.json"

EXCLUDED_MODEL_IDS = {
    "google/lyria-3-clip-preview",
    "google/lyria-3-pro-preview",
    "nvidia/nemotron-3.5-content-safety:free",
    "nvidia/nemotron-nano-12b-v2-vl:free",
    "poolside/laguna-xs.2:free",
}

CANONICAL_ALIAS_OVERRIDES = {
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free": "nemotron-free",
    "qwen/qwen3-next-80b-a3b-instruct:free": "summariser-free",
    "meta-llama/llama-3.3-70b-instruct:free": "llama-3.3-70b-free",
    "nvidia/nemotron-3-ultra-550b-a55b:free": "nemotron-ultra-free",
    "nvidia/nemotron-3-super-120b-a12b:free": "nemotron-super-free",
    "nvidia/nemotron-3-nano-30b-a3b:free": "nemotron-nano-30b-free",
    "nvidia/nemotron-nano-9b-v2:free": "nemotron-nano-9b-free",
    "openai/gpt-oss-120b:free": "gpt-oss-120b-free",
    "openai/gpt-oss-20b:free": "gpt-oss-20b-free",
    "qwen/qwen3-coder:free": "qwen3-coder-free",
    "poolside/laguna-m.1:free": "laguna-m-free",
    "poolside/laguna-xs-2.1:free": "laguna-xs-free",
    "tencent/hy3:free": "hy3-free",
    "cohere/north-mini-code:free": "cohere-north-free",
    "nousresearch/hermes-3-llama-3.1-405b:free": "hermes-405b-free",
    "meta-llama/llama-3.2-3b-instruct:free": "llama-3.2-3b-free",
    "cognitivecomputations/dolphin-mistral-24b-venice-edition:free": "dolphin-mistral-free",
    "liquid/lfm-2.5-1.2b-instruct:free": "lfm-instruct-free",
    "liquid/lfm-2.5-1.2b-thinking:free": "lfm-thinking-free",
    "google/gemma-4-26b-a4b-it:free": "gemma4-26b-free",
    "google/gemma-4-31b-it:free": "gemma4-31b-free",
}

STABLE_ALIAS_FALLBACKS = {
    "nemotron-free": [
        "summariser-free",
        "llama-3.3-70b-free",
        "nemotron-ultra-free",
        "nemotron-super-free",
        "gpt-oss-120b-free",
    ],
    "summariser-free": [
        "llama-3.3-70b-free",
        "nemotron-ultra-free",
        "nemotron-super-free",
        "hermes-405b-free",
        "gpt-oss-120b-free",
        "hy3-free",
    ],
}

TIER_ALIAS_SPECS = {
    "reasoning-free": {
        "primary": "nemotron-ultra-free",
        "preferred": [
            "nemotron-super-free",
            "nemotron-free",
            "nemotron-nano-30b-free",
            "gpt-oss-120b-free",
            "summariser-free",
            "laguna-m-free",
            "cohere-north-free",
            "gemma4-31b-free",
            "gpt-oss-20b-free",
            "nemotron-nano-9b-free",
            "lfm-thinking-free",
            "llama-3.3-70b-free",
        ],
        "tier": "reasoning",
        "notes": "Tier alias: reasoning-capable free models from the catalog. Base order is curated, then completed from the catalog snapshot; live dispatch order is re-ranked by observed reliability.",
    },
    "summarising-free": {
        "primary": "nemotron-ultra-free",
        "preferred": [
            "nemotron-super-free",
            "summariser-free",
            "hermes-405b-free",
            "gpt-oss-120b-free",
            "llama-3.3-70b-free",
            "hy3-free",
            "laguna-m-free",
            "qwen3-coder-free",
            "nemotron-nano-30b-free",
            "gpt-oss-20b-free",
            "gemma4-31b-free",
            "dolphin-mistral-free",
            "lfm-instruct-free",
        ],
        "tier": "summarising",
        "notes": "Tier alias: summarisation-capable free models from the catalog. Base order is curated, then completed from the catalog snapshot; live dispatch order is re-ranked by observed reliability.",
    },
    "classification-free": {
        "primary": "nemotron-super-free",
        "preferred": [
            "summariser-free",
            "nemotron-free",
            "nemotron-nano-30b-free",
            "laguna-xs-free",
            "nemotron-nano-9b-free",
            "cohere-north-free",
            "gemma4-26b-free",
            "llama-3.2-3b-free",
            "dolphin-mistral-free",
            "lfm-instruct-free",
        ],
        "tier": "classification",
        "notes": "Tier alias: classification-capable free models from the catalog. Base order is curated for fast structured-output tasks, then completed from the catalog snapshot.",
    },
    "long-context-free": {
        "primary": "nemotron-ultra-free",
        "preferred": [
            "nemotron-super-free",
            "qwen3-coder-free",
            "summariser-free",
            "laguna-m-free",
            "hy3-free",
            "gemma4-31b-free",
            "gemma4-26b-free",
            "hermes-405b-free",
            "llama-3.3-70b-free",
            "gpt-oss-120b-free",
        ],
        "tier": "long-context",
        "notes": "Tier alias: long-context free models from the catalog. Base order prefers broad context coverage, then fills from the catalog snapshot.",
    },
    "general-free": {
        "primary": "nemotron-ultra-free",
        "preferred": [
            "nemotron-super-free",
            "summariser-free",
            "gpt-oss-120b-free",
            "hermes-405b-free",
            "llama-3.3-70b-free",
            "nemotron-free",
            "laguna-m-free",
            "hy3-free",
            "gpt-oss-20b-free",
            "nemotron-nano-30b-free",
            "cohere-north-free",
            "qwen3-coder-free",
            "llama-3.2-3b-free",
            "dolphin-mistral-free",
            "lfm-instruct-free",
        ],
        "tier": "general",
        "include_all": True,
        "notes": "Tier alias: general-capability free models from the catalog. Use when task type is not specialised and maximum availability matters.",
    },
    "chat-free": {
        "primary": "llama-3.3-70b-free",
        "preferred": [
            "nemotron-ultra-free",
            "nemotron-super-free",
            "gpt-oss-120b-free",
            "hermes-405b-free",
            "summariser-free",
            "nemotron-free",
            "laguna-m-free",
            "gpt-oss-20b-free",
            "gemma4-31b-free",
            "nemotron-nano-30b-free",
            "hy3-free",
            "cohere-north-free",
            "dolphin-mistral-free",
            "lfm-instruct-free",
        ],
        "tier": "general",
        "include_all": True,
        "notes": "Chat alias: wide fallback chain for interactive chat via the proxy. Use as the BYOK model id in Zo AI settings. Live dispatch order is re-ranked by observed reliability.",
    },
}


def load_catalog(path: Path = CATALOG_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _is_supported_catalog_entry(entry: dict[str, Any]) -> bool:
    if entry.get("verification", {}).get("status", "passed") != "passed":
        return False
    if entry["id"] in EXCLUDED_MODEL_IDS:
        return False
    if not entry["id"].endswith(":free"):
        return False
    if entry.get("pricing", {}).get("prompt") != "0" or entry.get("pricing", {}).get("completion") != "0":
        return False
    modality = entry.get("architecture", {}).get("modality", "")
    return modality.endswith("->text")


def _default_alias(model_id: str) -> str:
    vendor, name = model_id.split("/", 1)
    slug = name.removesuffix(":free")
    slug = slug.replace(".", "-")
    slug = slug.replace("_", "-")
    slug = "-".join(part for part in slug.split("-") if part)
    return f"{vendor}-{slug}-free"


def canonical_alias_for_entry(entry: dict[str, Any]) -> str:
    return CANONICAL_ALIAS_OVERRIDES.get(entry["id"], _default_alias(entry["id"]))


def filtered_catalog_entries(catalog: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [entry for entry in catalog if _is_supported_catalog_entry(entry)]


def _entry_note(entry: dict[str, Any]) -> str:
    snippet = (entry.get("description_snippet") or "").strip()
    if snippet:
        sentence = snippet.split(". ", 1)[0].strip()
        if sentence and not sentence.endswith("."):
            sentence += "."
        return sentence
    return entry.get("name", entry["id"])


def _leaf_model_config(entry: dict[str, Any]) -> dict[str, Any]:
    modality = entry.get("architecture", {}).get("modality", "")
    return {
        "openrouter_id": entry["id"],
        "image_support": any(token in modality for token in ("image", "video", "audio")),
        "fallbacks": [],
        "notes": _entry_note(entry),
        "context_length": entry.get("context_length"),
        "tiers": entry.get("suggested_tier", []),
    }


def _ordered_unique_aliases(preferred: list[str], available: set[str], entry_map: dict[str, dict[str, Any]]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for alias in preferred:
        if alias in available and alias not in seen:
            ordered.append(alias)
            seen.add(alias)
    remaining = sorted(
        (alias for alias in available if alias not in seen),
        key=lambda alias: (
            -(entry_map[alias].get("context_length") or 0),
            entry_map[alias].get("openrouter_id", ""),
        ),
    )
    ordered.extend(remaining)
    return ordered


def build_models_config(catalog: list[dict[str, Any]]) -> dict[str, Any]:
    entries = filtered_catalog_entries(catalog)
    by_alias = {canonical_alias_for_entry(entry): entry for entry in entries}

    models: dict[str, Any] = {
        "_catalog_updated": max((entry.get("verified_at", "2026-07-09") for entry in catalog), default="2026-07-09"),
        "_catalog_source": "Tools/OpenRouterProxy/free-models-catalog.json",
        "_catalog_model_count": len(entries),
    }

    for alias in sorted(by_alias):
        models[alias] = _leaf_model_config(by_alias[alias])

    for alias, fallbacks in STABLE_ALIAS_FALLBACKS.items():
        if alias not in models:
            continue
        available = set(models.keys()) - {alias}
        models[alias]["fallbacks"] = [candidate for candidate in fallbacks if candidate in available]

    tier_members: dict[str, set[str]] = {}
    for alias, entry in by_alias.items():
        for tier in entry.get("suggested_tier", []):
            tier_members.setdefault(tier, set()).add(alias)

    for tier_alias, spec in TIER_ALIAS_SPECS.items():
        primary = spec["primary"]
        if spec.get("include_all"):
            available = set(by_alias.keys())
        else:
            available = set(tier_members.get(spec["tier"], set()))
        if not available:
            continue
        if primary not in available:
            primary = _ordered_unique_aliases(spec["preferred"], available, models)[0]
        ordered = _ordered_unique_aliases(spec["preferred"], available - {primary}, models)
        models[tier_alias] = {
            "openrouter_id": models[primary]["openrouter_id"],
            "image_support": models[primary]["image_support"],
            "fallbacks": ordered,
            "notes": spec["notes"],
        }

    for alias in STABLE_ALIAS_FALLBACKS:
        if alias not in models and "classification-free" in models:
            models[alias] = dict(models["classification-free"])
            models[alias]["fallbacks"] = list(models["classification-free"]["fallbacks"])
            models[alias]["notes"] = "Compatibility alias routed through verified classification models; previous upstream unavailable or failed verification."
    return models


def main() -> None:
    catalog = load_catalog()
    models = build_models_config(catalog)
    MODELS_PATH.write_text(json.dumps(models, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
