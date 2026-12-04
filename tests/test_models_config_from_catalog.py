import json
import unittest
from pathlib import Path

from scripts.build_models_config import (
    CATALOG_PATH,
    MODELS_PATH,
    TIER_ALIAS_SPECS,
    build_models_config,
    canonical_alias_for_entry,
    filtered_catalog_entries,
    load_catalog,
)


class ModelsConfigFromCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog(CATALOG_PATH)
        cls.entries = filtered_catalog_entries(cls.catalog)
        cls.generated = build_models_config(cls.catalog)
        cls.saved = json.loads(MODELS_PATH.read_text(encoding="utf-8"))

    def test_saved_models_json_matches_generator(self):
        self.assertEqual(self.saved, self.generated)

    def test_every_supported_catalog_model_has_one_canonical_alias(self):
        expected_aliases = {canonical_alias_for_entry(entry) for entry in self.entries}
        saved_aliases = {
            alias for alias, config in self.saved.items()
            if isinstance(config, dict) and "tiers" in config
        }
        self.assertEqual(saved_aliases, expected_aliases)

    def test_tier_aliases_cover_catalog_tiers(self):
        for tier_alias, spec in TIER_ALIAS_SPECS.items():
            if spec.get("include_all"):
                expected_ids = {entry["id"] for entry in self.entries}
            else:
                expected_ids = {
                    entry["id"]
                    for entry in self.entries
                    if spec["tier"] in entry.get("suggested_tier", [])
                }
            actual_ids = {
                self.saved[tier_alias]["openrouter_id"],
                *[self.saved[alias]["openrouter_id"] for alias in self.saved[tier_alias]["fallbacks"]],
            }
            self.assertEqual(actual_ids, expected_ids, tier_alias)

    def test_stable_aliases_preserved(self):
        self.assertEqual(
            self.saved["nemotron-free"]["openrouter_id"],
            self.saved["classification-free"]["openrouter_id"],
        )
        self.assertEqual(
            self.saved["summariser-free"]["openrouter_id"],
            self.saved["classification-free"]["openrouter_id"],
        )

    def test_unverified_models_are_excluded(self):
        verified_ids = {entry["id"] for entry in self.entries}
        self.assertTrue(verified_ids)
        for entry in self.catalog:
            if entry.get("verification", {}).get("status") != "passed":
                self.assertNotIn(entry["id"], verified_ids)

    def test_missing_preferred_models_do_not_break_generation(self):
        result = build_models_config([self.entries[0]])
        for alias in TIER_ALIAS_SPECS:
            self.assertEqual(result[alias]["openrouter_id"], self.entries[0]["id"])


if __name__ == "__main__":
    unittest.main()
