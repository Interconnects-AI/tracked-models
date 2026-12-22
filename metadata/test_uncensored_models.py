"""Tests for the uncensored derivative catalog."""

from __future__ import annotations

import unittest

from metadata.uncensored_models import build_rows, detect_formats, is_uncensored, named_parent, resolve_parent

PARENTS = ["Qwen/Qwen3-8B", "Qwen/Qwen3-14B", "meta-llama/Llama-3.1-8B-Instruct"]
REGIONS = {"qwen": "china", "meta-llama": "us"}
OVERRIDES = {"aliases": {}, "include": {}, "exclude": {"a/Qwen3-8B-Uncensored-Merge": "merge"}}


def repo(model_id, *bases, tags=(), downloads=500_000):
    return {"id": model_id, "tags": [*(f"base_model:{base}" for base in bases), *tags], "library_name": None,
            "downloads_all_time": downloads, "created_at": "2025-04-28T12:00:00.000Z", "card_data": {}}


def nothing(_):
    return None


class UncensoredModelTests(unittest.TestCase):
    def test_marker_comes_from_the_name_or_author_tags(self) -> None:
        self.assertTrue(is_uncensored(repo("a/Qwen3-8B-abliterated")))
        self.assertTrue(is_uncensored(repo("a/Qwen3-8B-tuned", tags=["uncensored"])))
        # A base_model reference, the author name and unrelated words don't count.
        self.assertFalse(is_uncensored(repo("a/Qwen3-8B-GGUF", "b/Qwen3-8B-uncensored")))
        self.assertFalse(is_uncensored(repo("uncensored-ai/Qwen3-8B-GGUF")))
        self.assertFalse(is_uncensored(repo("a/Firecracker-8B")))

    def test_lineage_is_followed_to_the_tracked_checkpoint(self) -> None:
        middle = repo("b/Qwen3-8B-abliterated", "Qwen/Qwen3-8B")
        lookup = {"b/qwen3-8b-abliterated": middle}.get
        quant = repo("c/Special-abliterated-GGUF", "b/Qwen3-8B-abliterated", tags=["gguf"])
        self.assertEqual(resolve_parent(quant, PARENTS, {}, lookup), "Qwen/Qwen3-8B")

    def test_merges_of_different_makers_have_no_parent(self) -> None:
        merge = repo("a/mix-uncensored", "Qwen/Qwen3-8B", "meta-llama/Llama-3.1-8B-Instruct")
        self.assertIsNone(resolve_parent(merge, PARENTS, {}, nothing))

    def test_name_is_the_fallback(self) -> None:
        self.assertEqual(named_parent("a/Qwen3-14B-heretic", PARENTS), "Qwen/Qwen3-14B")
        self.assertIsNone(named_parent("a/Unknown-7B-heretic", PARENTS))

    def test_plain_fp8_is_not_full_weights(self) -> None:
        self.assertEqual(detect_formats(repo("a/Qwen3-8B-Uncensored-FP8")), ["fp8"])
        quantized = {**repo("a/Qwen3-8B-abliterated"), "config": {"quantization_config": {"quant_method": "fp8"}}}
        self.assertEqual(detect_formats(quantized), ["fp8"])
        self.assertEqual(detect_formats(repo("a/Qwen3-8B-Uncensored-FP8-GGUF", tags=["gguf"])), ["gguf"])
        self.assertEqual(detect_formats(repo("a/Qwen3-8B-abliterated-BF16")), [])

    def test_rows_cover_full_weights_and_quantized_copies(self) -> None:
        rows = build_rows(
            [
                repo("a/Qwen3-8B-abliterated", "Qwen/Qwen3-8B"),
                repo("a/Qwen3-8B-abliterated-GGUF", "Qwen/Qwen3-8B", tags=["gguf"]),
                repo("a/Qwen3-8B-abliterated-small", "Qwen/Qwen3-8B", downloads=99_999),
                repo("a/Qwen3-8B-abliterated-LoRA", "Qwen/Qwen3-8B"),
                repo("a/Qwen3-8B-abliterated-text-encoder", "Qwen/Qwen3-8B"),
                repo("a/Qwen3-8B-Uncensored-Merge", "Qwen/Qwen3-8B"),
                repo("a/Qwen3-8B-abliterated-tracked", "Qwen/Qwen3-8B"),
            ],
            PARENTS, {"a/qwen3-8b-abliterated-tracked"}, REGIONS, OVERRIDES, nothing,
        )
        self.assertEqual([(row["model"], row["local_formats"], row["parent_region"]) for row in rows],
                         [("Qwen3-8B-abliterated", "", "china"), ("Qwen3-8B-abliterated-GGUF", "gguf", "china")])


if __name__ == "__main__":
    unittest.main()
