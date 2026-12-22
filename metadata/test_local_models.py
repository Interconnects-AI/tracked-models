"""Tests for the conversion-only local model catalog."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from metadata.local_models import (
    CatalogError,
    best_parent,
    build_rows,
    canonical_parent,
    detect_formats,
    keep_logged,
    name_preserves_parent,
    rejection,
    validate_catalog,
    write_catalog,
)

PARENTS = ["Qwen/Qwen3-8B", "meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen3-14B"]
REGIONS = {"qwen": "china", "meta-llama": "us"}
OVERRIDES = {
    "aliases": {"meta-llama/Meta-Llama-3.1-8B-Instruct": "meta-llama/Llama-3.1-8B-Instruct"},
    "include": {"someone/odd-name-awq": {"parent": "Qwen/Qwen3-14B", "formats": ["awq"]}},
    "exclude": {"someone/Qwen3-8B-GGUF": "pruned: reviewed."},
}


def child(model_id, parent, *, downloads=500_000, tags=(), relation="quantized", **extra):
    return {
        "id": model_id,
        "tags": [f"base_model:{parent}", f"base_model:{relation}:{parent}", *tags],
        "library_name": extra.pop("library_name", None),
        "downloads_all_time": downloads,
        "created_at": "2025-04-28T12:00:00.000Z",
        "card_data": extra.pop("card_data", {}),
        **extra,
    }


def rows_for(*candidates):
    return build_rows(candidates, PARENTS, set(), REGIONS, OVERRIDES)


class LocalModelTests(unittest.TestCase):
    def test_direct_conversion_credits_the_original_parent(self) -> None:
        [row] = rows_for(("Qwen/Qwen3-8B", child("unsloth/Qwen3-8B-GGUF", "Qwen/Qwen3-8B", tags=["gguf"])))
        self.assertEqual(
            row,
            {
                "org": "unsloth",
                "model": "Qwen3-8B-GGUF",
                "modelId": "unsloth/Qwen3-8B-GGUF",
                "parent_model_id": "Qwen/Qwen3-8B",
                "parent_org": "Qwen",
                "parent_region": "china",
                "local_formats": "gguf",
                "created_at": "2025-04-28",
            },
        )

    def test_formats_come_from_library_tags_config_and_files(self) -> None:
        model = {
            "library_name": "mlx",
            "tags": ["compressed-tensors"],
            "config": {"quantization_config": {"quant_method": "awq"}},
            "siblings": ["model-Q4_K_M.gguf", "README.md"],
        }
        self.assertEqual(detect_formats(model), ["gguf", "mlx", "awq", "compressed-tensors"])

    def test_litert_bundles_are_on_device_conversions(self) -> None:
        self.assertEqual(detect_formats({"library_name": "litert-lm", "tags": []}), ["litert"])
        self.assertEqual(detect_formats({"tags": ["tflite"]}), ["litert"])
        self.assertEqual(detect_formats({"tags": [], "siblings": ["model-int4.litertlm"]}), ["litert"])
        official = {"id": "Qwen/Qwen3-8B-litert-lm", "tags": ["litert-lm"], "downloads_all_time": 50}
        self.assertEqual(
            [row["local_formats"] for row in rows_for(("Qwen/Qwen3-8B", official))], ["litert"]
        )

    def test_executorch_exports_are_on_device_conversions(self) -> None:
        self.assertEqual(detect_formats({"tags": ["executorch"]}), ["executorch"])
        self.assertEqual(detect_formats({"tags": [], "siblings": ["cuda-int4/model.pte"]}), ["executorch"])
        official = child("Qwen/Qwen3-8B-ExecuTorch", "Qwen/Qwen3-8B", downloads=50, tags=["executorch"])
        self.assertEqual(
            [row["local_formats"] for row in rows_for(("Qwen/Qwen3-8B", official))], ["executorch"]
        )

    def test_format_named_only_in_the_repo_name_is_not_evidence(self) -> None:
        model = child("someone/Qwen3-8B-GGUF-soon", "Qwen/Qwen3-8B")
        self.assertEqual(rejection(model, "Qwen/Qwen3-8B", {}), "no_format_evidence")

    def test_modified_descendants_are_excluded(self) -> None:
        cases = {
            "someone/Qwen3-8B-REAP-GGUF": {},
            "someone/Qwen3-8B-abliterated-GGUF": {},
            "someone/Qwen3-8B-GGUF-x": {"relation": "finetune"},
            "someone/Qwen3-8B-mlx": {"tags": ["gguf", "pruned"]},
            "someone/Roleplay-Qwen3-8B-GGUF": {},
        }
        for model_id, extra in cases.items():
            with self.subTest(model_id):
                tags = extra.get("tags", ["gguf"])
                model = child(model_id, "Qwen/Qwen3-8B", tags=tags, relation=extra.get("relation", "quantized"))
                self.assertIsNotNone(rejection(model, "Qwen/Qwen3-8B", {}))
                self.assertEqual(rows_for(("Qwen/Qwen3-8B", model)), [])

    def test_untagged_official_conversions_count_by_name(self) -> None:
        untagged = {"id": "Qwen/Qwen3-8B-GGUF", "tags": ["gguf"], "downloads_all_time": 50}
        qat = child("Qwen/Qwen3-8B-qat-q4_0-gguf", "Qwen/Qwen3-8B", tags=["gguf"], downloads=10)
        self.assertEqual(
            [row["modelId"] for row in rows_for(("Qwen/Qwen3-8B", untagged), ("Qwen/Qwen3-8B", qat))],
            ["Qwen/Qwen3-8B-GGUF", "Qwen/Qwen3-8B-qat-q4_0-gguf"],
        )
        # A third party must still declare its base model.
        stray = {"id": "someone/Qwen3-8B-GGUF", "tags": ["gguf"], "downloads_all_time": 10**7}
        self.assertEqual(rejection(stray, "Qwen/Qwen3-8B", {}), "not_single_parent")

    def test_multi_parent_repositories_are_excluded(self) -> None:
        model = child("someone/Qwen3-8B-GGUF-2", "Qwen/Qwen3-8B", tags=["gguf", "base_model:Qwen/Qwen3-14B"])
        self.assertEqual(rejection(model, "Qwen/Qwen3-8B", {}), "not_single_parent")

    def test_legacy_parent_ids_without_an_organization_are_handled(self) -> None:
        model = child("someone/Qwen3-8B-GGUF", "Qwen/Qwen3-8B", tags=["gguf"],
                      card_data={"base_model": ["gpt2", "Qwen/Qwen3-8B"]})
        self.assertEqual(best_parent(model["id"], ["gpt2", "qwen/qwen3-8b"]), "qwen/qwen3-8b")
        self.assertEqual(rows_for(("Qwen/Qwen3-8B", model)), [])

    def test_builds_and_snapshots_of_one_checkpoint_count_as_one_parent(self) -> None:
        flash = "deepseek-ai/DeepSeek-V4.1-Flash"
        dated = [flash, f"{flash}-1017", f"{flash}-1214"]
        repo = child("antirez/deepseek-v4.1-flash-gguf", flash, tags=["gguf"], card_data={"base_model": dated})
        self.assertIsNone(rejection(repo, flash, {}))
        self.assertEqual(rejection(repo, dated[1], {}), "names_another_parent")
        self.assertEqual(best_parent(repo["id"], dated), flash)
        # A conversion that names a snapshot is credited to that snapshot.
        for parent in dated[1:]:
            named = child(f"x/{parent.split('/')[1]}-GGUF", parent, tags=["gguf"], card_data={"base_model": dated})
            self.assertEqual(best_parent(named["id"], dated), parent)
            self.assertIsNone(rejection(named, parent, {}))
            self.assertEqual(rejection(named, flash, {}), "names_another_parent")
            rows = build_rows([(flash, named)], dated, set(), {"deepseek-ai": "china"}, OVERRIDES)
            self.assertEqual([row["parent_model_id"] for row in rows], [parent])
        merge = child("x/Qwen3-8B-GGUF", "Qwen/Qwen3-8B", tags=["gguf"],
                      card_data={"base_model": ["Qwen/Qwen3-8B", "Qwen/Qwen3-14B"]})
        self.assertEqual(rejection(merge, "Qwen/Qwen3-8B", {}), "not_single_parent")

    def test_declared_parents_allow_routine_name_omissions(self) -> None:
        for name, parent in (
            ("nvidia/Gemma-4-26B-A4B-NVFP4", "google/gemma-4-26B-A4B-it"),
            ("google/gemma-4-12B-it-qat-q4_0-gguf", "google/gemma-4-12B-it-qat-q4_0-unquantized"),
            ("unsloth/Nemotron-3-Nano-30B-A3B-GGUF", "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"),
        ):
            self.assertTrue(name_preserves_parent(name, parent, declared=True), name)
            self.assertFalse(name_preserves_parent(name, parent), name)
        self.assertTrue(name_preserves_parent("unsloth/Qwen3-8B-MTP-GGUF", "Qwen/Qwen3-8B"))
        self.assertFalse(name_preserves_parent("x/Qwen3-8B-Coder-GGUF", "Qwen/Qwen3-8B", declared=True))

    def test_known_converters_survive_missing_or_inferred_relations(self) -> None:
        inferred = child("litert-community/Qwen3-8B", "Qwen/Qwen3-8B", relation="finetune", library_name="litert-lm")
        self.assertIsNone(rejection(inferred, "Qwen/Qwen3-8B", {}))
        stated = {**inferred, "card_data": {"base_model_relation": "finetune"}}
        self.assertEqual(rejection(stated, "Qwen/Qwen3-8B", {}), "modified_relation")
        self.assertEqual(rejection({**inferred, "id": "x/Qwen3-8B"}, "Qwen/Qwen3-8B", {}), "modified_relation")
        bare = {**inferred, "id": "mlx-community/Qwen3-8B-4bit", "tags": ["mlx"]}
        self.assertIsNone(rejection(bare, "Qwen/Qwen3-8B", {}))
        self.assertEqual(rejection({**bare, "id": "x/Qwen3-8B-4bit"}, "Qwen/Qwen3-8B", {}), "not_single_parent")

    def test_local_engine_packs_are_conversions(self) -> None:
        for fmt in ("basalt", "strata", "ninfer"):
            repo = {"id": "x/y", "siblings": [f"model.{fmt}"]}
            self.assertEqual(detect_formats(repo), [fmt])

    def test_logged_rows_are_never_reclassified_or_dropped(self) -> None:
        def row(model_id, parent):
            return build_rows([(parent, child(model_id, parent, tags=["gguf"], relation="quantized",
                              card_data={"base_model_relation": "quantized"}))], PARENTS, set(), REGIONS, OVERRIDES)[0]

        logged = [row("a/one", PARENTS[0]), row("b/two", PARENTS[0]), row("c/three", PARENTS[0])]
        fresh = [row("a/one", PARENTS[2]), row("d/four", PARENTS[2])]
        overrides = {**OVERRIDES, "exclude": {"c/three": "reviewed."}}
        result = keep_logged(fresh, logged, PARENTS, set(), overrides)
        self.assertEqual(
            {r["modelId"]: r["parent_model_id"] for r in result},
            {"a/one": PARENTS[0], "b/two": PARENTS[0], "d/four": PARENTS[2]},
        )
        self.assertNotIn("b/two", [r["modelId"] for r in keep_logged([], logged, PARENTS, {"b/two"}, overrides)])

    def test_admission_requires_official_publisher_or_lifetime_downloads(self) -> None:
        third_party = child("someone/Qwen3-8B-AWQ", "Qwen/Qwen3-8B", tags=["awq"], downloads=99_999)
        official = child("Qwen/Qwen3-8B-AWQ", "Qwen/Qwen3-8B", tags=["awq"], downloads=10)
        popular = child("other/Qwen3-8B-AWQ", "Qwen/Qwen3-8B", tags=["awq"], downloads=100_000)
        rows = rows_for(*(("Qwen/Qwen3-8B", m) for m in (third_party, official, popular)))
        self.assertEqual([row["modelId"] for row in rows], ["other/Qwen3-8B-AWQ", "Qwen/Qwen3-8B-AWQ"])

    def test_reviewed_includes_skip_the_download_floor(self) -> None:
        reviewed = {"id": "someone/odd-name-awq", "tags": [], "downloads_all_time": 12}
        rows = rows_for(("", reviewed))
        self.assertEqual([row["modelId"] for row in rows], ["someone/odd-name-awq"])

    def test_overrides_include_exclude_and_resolve_aliases(self) -> None:
        renamed = child(
            "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
            "meta-llama/Meta-Llama-3.1-8B-Instruct",
            tags=["gguf"],
        )
        rows = rows_for(
            ("meta-llama/Llama-3.1-8B-Instruct", renamed),
            ("", {"id": "someone/odd-name-awq", "tags": [], "downloads_all_time": 200_000}),
            ("Qwen/Qwen3-8B", child("someone/Qwen3-8B-GGUF", "Qwen/Qwen3-8B", tags=["gguf"])),
        )
        self.assertEqual(
            [(row["modelId"], row["parent_model_id"], row["local_formats"]) for row in rows],
            [
                ("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "meta-llama/Llama-3.1-8B-Instruct", "gguf"),
                ("someone/odd-name-awq", "Qwen/Qwen3-14B", "awq"),
            ],
        )

    def test_catalog_is_deterministic_and_validates(self) -> None:
        candidates = [
            ("Qwen/Qwen3-8B", child("b/Qwen3-8B-GGUF", "Qwen/Qwen3-8B", tags=["gguf"])),
            ("Qwen/Qwen3-8B", child("A/Qwen3-8B-MLX", "Qwen/Qwen3-8B", library_name="mlx")),
        ]
        rows = rows_for(*candidates)
        self.assertEqual(rows, rows_for(*reversed(candidates)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "local-models.csv"
            write_catalog(rows, path)
            self.assertEqual(len(validate_catalog(path, PARENTS, PARENTS, REGIONS)), 2)
            path.write_text(path.read_text().replace("china", "us", 1))
            with self.assertRaisesRegex(CatalogError, "parent_region"):
                validate_catalog(path, PARENTS, PARENTS, REGIONS)

    def test_quantized_parents_canonicalize_to_non_quantized_siblings(self) -> None:
        parents = [
            "zai-org/GLM-5.3",
            "zai-org/GLM-5.3-BF16",
            "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
            "nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8",
            "Qwen/Qwen3-8B",
            "Qwen/Qwen3-8B-FP8",
            "microsoft/bitnet-b1.58-2B-4T",
            "microsoft/bitnet-b1.58-2B-4T-bf16",
        ]
        regions = {"zai-org": "china", "nvidia": "us", "qwen": "china", "microsoft": "us"}
        canonical = {p.casefold(): p for p in parents}
        self.assertEqual(canonical_parent("zai-org/GLM-5.3", canonical), "zai-org/GLM-5.3-BF16")
        self.assertEqual(
            canonical_parent("nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8", canonical),
            "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
        )
        self.assertEqual(canonical_parent("Qwen/Qwen3-8B-FP8", canonical), "Qwen/Qwen3-8B")
        self.assertEqual(
            canonical_parent("microsoft/bitnet-b1.58-2B-4T", canonical),
            "microsoft/bitnet-b1.58-2B-4T",
        )
        self.assertTrue(
            name_preserves_parent("unsloth/GLM-5.3-GGUF", "zai-org/GLM-5.3-BF16")
        )

        # Conversions referencing an FP8 default or -FP8 repo normalize to -BF16 regardless of order.
        glm_child = child("unsloth/GLM-5.3-GGUF", "zai-org/GLM-5.3", tags=["gguf"])
        nemo_child = child(
            "nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF",
            "nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8",
            tags=["gguf"],
            card_data={"base_model_relation": "quantized"},
        )
        candidates = [
            ("zai-org/GLM-5.3-BF16", glm_child),
            ("zai-org/GLM-5.3", glm_child),
            ("nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16", nemo_child),
            ("nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8", nemo_child),
        ]
        rows = build_rows(candidates, parents, set(), regions, {"aliases": {}, "include": {}, "exclude": {}})
        self.assertEqual(
            [(r["modelId"], r["parent_model_id"]) for r in rows],
            [
                ("nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF", "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"),
                ("unsloth/GLM-5.3-GGUF", "zai-org/GLM-5.3-BF16"),
            ],
        )
        self.assertEqual(
            rows,
            build_rows(
                reversed(candidates),
                parents,
                set(),
                regions,
                {"aliases": {}, "include": {}, "exclude": {}},
            ),
        )

        # validate_catalog rejects rows that still point to a quantized sibling.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "local-models.csv"
            write_catalog(rows, path)
            self.assertEqual(len(validate_catalog(path, parents, parents, regions)), 2)
            path.write_text(path.read_text().replace("zai-org/GLM-5.3-BF16", "zai-org/GLM-5.3", 1))
            with self.assertRaisesRegex(CatalogError, "non-quantized sibling"):
                validate_catalog(path, parents, parents, regions)


if __name__ == "__main__":
    unittest.main()
