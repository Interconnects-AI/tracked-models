import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import yaml

import sync_hf_models


class NativeMistralFormatTests(unittest.TestCase):
    def test_params_json_counts_as_model_metadata(self):
        policy = yaml.safe_load(Path("policy/model_policy.yml").read_text())
        for name in ("NemoChonk-Nano-95B-A7B-Preview", "NemoChonk-Flash-422B-A24B-Preview"):
            model = SimpleNamespace(
                id=f"mistralai/{name}",
                tags=["vLLM", "conversational", "image-text-to-text"],
                pipeline_tag="image-text-to-text",
                downloads=500_000,
                siblings=[
                    SimpleNamespace(rfilename="consolidated-00001-of-00002.safetensors"),
                    SimpleNamespace(rfilename="params.json"),
                ],
            )
            self.assertEqual(sync_hf_models.classify_model(model, policy, set()).bucket, "primary")
            model.siblings.pop()
            self.assertEqual(sync_hf_models.classify_model(model, policy, set()).bucket, "reject")


class ManualReviewOrderingTests(unittest.TestCase):
    def test_sorted_review_rows_puts_newest_dates_first_and_unknown_last(self):
        rows = [
            sync_hf_models.ReviewItem(
                "EleutherAI/older-model",
                "valid LLM/VLM tag but no known family match",
                datetime(2026, 11, 1, 15, 31, tzinfo=timezone.utc),
            ),
            sync_hf_models.ReviewItem(
                "microsoft/Sico-GUI-9B",
                "valid LLM/VLM tag but no known family match",
                datetime(2026, 12, 4, 7, 6, 55, tzinfo=timezone.utc),
            ),
            sync_hf_models.ReviewItem(
                "org/no-date",
                "untagged related model with HF metadata",
                None,
            ),
            sync_hf_models.ReviewItem(
                "Zyphra/ZAYA1.5-8B-Diffusion",
                "valid LLM/VLM tag but no known family match",
                datetime(2026, 12, 9, 13, 1, tzinfo=timezone.utc),
            ),
            sync_hf_models.ReviewItem(
                "microsoft/Sico-GUI-2B",
                "valid LLM/VLM tag but no known family match",
                datetime(2026, 12, 4, 7, 6, 50, tzinfo=timezone.utc),
            ),
        ]

        ordered = sync_hf_models.sorted_review_rows(rows)
        self.assertEqual(
            [row.model_id for row in ordered],
            [
                "Zyphra/ZAYA1.5-8B-Diffusion",
                "microsoft/Sico-GUI-2B",
                "microsoft/Sico-GUI-9B",
                "EleutherAI/older-model",
                "org/no-date",
            ],
        )

    def test_write_report_renders_manual_review_newest_first_with_created_column(self):
        review_rows = [
            sync_hf_models.ReviewItem(
                "baidu/Unlimited-SVG",
                "valid LLM/VLM tag but no known family match",
                datetime(2026, 11, 25, 3, 40, tzinfo=timezone.utc),
            ),
            sync_hf_models.ReviewItem(
                "Zyphra/ZAYA1.5-8B-Diffusion",
                "valid LLM/VLM tag but no known family match",
                datetime(2026, 12, 9, 13, 1, tzinfo=timezone.utc),
            ),
            sync_hf_models.ReviewItem(
                "org/unknown-date",
                "untagged related model with HF metadata",
                None,
            ),
        ]

        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "report.md"
            sync_hf_models.write_report(
                report_path=report_path,
                sync_after=datetime(2026, 10, 30, tzinfo=timezone.utc),
                additions_by_path={"models.csv": [], "extra_models.csv": []},
                review_rows=review_rows,
                rejected_by_reason={},
                mention="@xeophon",
            )
            content = report_path.read_text()

        expected_section = "\n".join(
            [
                "## Needs manual review",
                "",
                "| created | modelId | reason |",
                "|---|---|---|",
                "| 2026-12-09 | `Zyphra/ZAYA1.5-8B-Diffusion` | valid LLM/VLM tag but no known family match |",
                "| 2026-11-25 | `baidu/Unlimited-SVG` | valid LLM/VLM tag but no known family match |",
                "| unknown | `org/unknown-date` | untagged related model with HF metadata |",
            ]
        )
        self.assertIn(expected_section, content)

    def test_policy_matches_deepseek_v4_1_and_rejects_solospec(self):
        policy = yaml.safe_load(
            (sync_hf_models.REPO_ROOT / "policy" / "model_policy.yml").read_text()
        )
        siblings = [
            SimpleNamespace(rfilename="model.safetensors"),
            SimpleNamespace(rfilename="config.json"),
        ]
        deepseek = SimpleNamespace(
            id="deepseek-ai/DeepSeek-V4.1-Flash-1214",
            pipeline_tag="image-text-to-text",
            tags=["transformers", "safetensors"],
            siblings=siblings,
            downloads=0,
        )
        solospec = SimpleNamespace(
            id="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec",
            pipeline_tag="text-generation",
            tags=["peft", "safetensors", "lora"],
            siblings=siblings,
            downloads=74,
        )
        zaya = SimpleNamespace(
            id="Zyphra/ZAYA1.5-8B-Diffusion",
            pipeline_tag="text-generation",
            tags=["transformers", "safetensors"],
            siblings=siblings,
            downloads=1413,
        )
        zwz2 = SimpleNamespace(
            id="inclusionAI/ZwZ2-27B-Qwen3.8",
            pipeline_tag="image-text-to-text",
            tags=["transformers", "safetensors"],
            siblings=siblings,
            downloads=1279,
        )
        nvidia_mimo = SimpleNamespace(
            id="nvidia/MiMo-V2.6-Flash-RL-NVFP4",
            pipeline_tag="image-text-to-text",
            tags=["safetensors"],
            siblings=siblings,
            downloads=1227,
        )

        self.assertEqual(
            sync_hf_models.classify_model(deepseek, policy, set()).bucket, "primary"
        )
        self.assertEqual(
            sync_hf_models.classify_model(zaya, policy, set()).bucket, "primary"
        )
        self.assertEqual(
            sync_hf_models.classify_model(zwz2, policy, set()).bucket, "extra"
        )
        self.assertEqual(
            sync_hf_models.classify_model(solospec, policy, set()).bucket, "reject"
        )
        self.assertEqual(
            sync_hf_models.classify_model(nvidia_mimo, policy, set()).bucket, "reject"
        )

    def test_tencent_hy_numeric_releases(self):
        policy = yaml.safe_load(Path("policy/model_policy.yml").read_text())
        for name in ("Hy4", "Hy4.1-flash", "Hy4.2-flash-FP8", "Hy5.1", "Hy4.1-Decision", "Hy4X"):
            model = SimpleNamespace(
                id=f"tencent/{name}", tags=["image-text-to-text"],
                pipeline_tag="image-text-to-text", downloads=500_000,
                siblings=[SimpleNamespace(rfilename=f) for f in ("config.json", "model.safetensors")],
            )
            result = sync_hf_models.classify_model(model, policy, set())
            self.assertEqual(result.bucket == "primary", name not in ("Hy4.1-Decision", "Hy4X"), name)

    def test_bf16_precision_sibling_of_tracked_model_auto_adds_even_when_untagged(self):
        policy = yaml.safe_load(
            (sync_hf_models.REPO_ROOT / "policy" / "model_policy.yml").read_text()
        )
        siblings = [
            SimpleNamespace(rfilename="model.safetensors"),
            SimpleNamespace(rfilename="config.json"),
        ]
        tracked = {"stepfun-ai": [("Step-5-Preview", "models.csv")]}
        bf16 = SimpleNamespace(
            id="stepfun-ai/Step-5-Preview-BF16",
            pipeline_tag=None,
            tags=["safetensors", "step5_vl"],
            siblings=siblings,
            downloads=12_965,
        )
        variant_path = sync_hf_models.find_variant_path(
            "stepfun-ai", "Step-5-Preview-BF16", set(bf16.tags), tracked
        )
        self.assertEqual(variant_path, "models.csv")
        self.assertTrue(sync_hf_models.is_full_precision_variant("Step-5-Preview-BF16"))
        self.assertFalse(sync_hf_models.is_full_precision_variant("Step-5-Preview-FP8"))
        self.assertEqual(
            sync_hf_models.classify_model(
                bf16, policy, set(), variant_path=variant_path
            ).bucket,
            "primary",
        )

        # Integer/GGUF conversions of the same tracked checkpoint must still be rejected.
        int4 = SimpleNamespace(
            id="stepfun-ai/Step-5-Preview-INT4",
            pipeline_tag="text-generation",
            tags=["safetensors"],
            siblings=siblings,
            downloads=10_000,
        )
        self.assertEqual(
            sync_hf_models.classify_model(
                int4, policy, set(), variant_path="models.csv"
            ).bucket,
            "reject",
        )


if __name__ == "__main__":
    unittest.main()
