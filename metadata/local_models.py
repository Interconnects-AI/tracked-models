#!/usr/bin/env python3
# /// script
# dependencies = [
#   "huggingface_hub>=1,<2",
# ]
# ///
"""Generate and validate local-models.csv.

A local model is a conversion-only copy (GGUF, MLX, AWQ, LiteRT, ExecuTorch, ...) of a models.csv
checkpoint. Fine-tuned, pruned, merged, distilled and other modified
descendants are excluded. Downloads are credited to the original parent's
organization and region, never the converter.

    uv run metadata/local_models.py            # regenerate from the Hugging Face API
    python metadata/local_models.py --validate # check the committed CSV
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = REPO_ROOT / "local-models.csv"
OVERRIDES_PATH = REPO_ROOT / "metadata" / "local_models_overrides.json"
REGIONS_PATH = REPO_ROOT / "metadata" / "organization_regions.csv"
MODELS_PATH = REPO_ROOT / "models.csv"
EXTRA_MODELS_PATH = REPO_ROOT / "extra_models.csv"

# Lifetime counts never decrease, so admission is a pure function of current
# data: once a conversion qualifies it stays qualified.
MIN_LIFETIME_DOWNLOADS = 100_000
COLUMNS = (
    "org",
    "model",
    "modelId",
    "parent_model_id",
    "parent_org",
    "parent_region",
    "local_formats",
    "created_at",
)
FORMATS = (
    "gguf",
    "mlx",
    "awq",
    "gptq",
    "exl2",
    "onnx",
    "openvino",
    "hqq",
    "exl3",
    "bitsandbytes",
    "aqlm",
    "quanto",
    "ggml",
    "compressed-tensors",
    "auto-round",
    "modelopt",
    "litert",
    "executorch",
    "basalt",
    "strata",
    "ninfer",
)
FORMAT_ALIASES = {
    **{fmt: fmt for fmt in FORMATS},
    "mlx-lm": "mlx",
    "mlx-vlm": "mlx",
    "autoawq": "awq",
    "auto-awq": "awq",
    "auto-gptq": "gptq",
    "autogptq": "gptq",
    "auto_gptq": "gptq",
    "gptqmodel": "gptq",
    "onnxruntime": "onnx",
    "onnxruntime-web": "onnx",
    "onnxruntime-genai": "onnx",
    "exllamav3": "exl3",
    "exllama-v3": "exl3",
    "bits-and-bytes": "bitsandbytes",
    "bnb": "bitsandbytes",
    "optimum-quanto": "quanto",
    "autoround": "auto-round",
    "auto_round": "auto-round",
    "model optimizer": "modelopt",
    # LiteRT is the on-device runtime formerly called TensorFlow Lite.
    "litert-lm": "litert",
    "tflite": "litert",
}
# Name or tag markers of a modified descendant rather than a plain conversion.
MODIFICATION_WORDS = (
    "sft",
    "dpo",
    "orpo",
    "grpo",
    "rlhf",
    "finetune",
    "finetuned",
    "tuned",
    "lora",
    "qlora",
    "adapter",
    "merge",
    "merged",
    "reap",
    "pruned",
    "pruning",
    "abliterated",
    "abliteration",
    "obliterated",
    "heretic",
    "uncensored",
    "unbound",
    "derisked",
    "unrestricted",
    "crack",
    "distill",
    "distilled",
)
MODIFICATION_TAGS = frozenset(
    {"reap", "expert-pruning", "pruned", "pruning", "abliterated", "abliteration", "heretic", "uncensored"}
)
# Tokens a converter may put around the parent's name (Q4_K_M, 4bit, imatrix, ...).
CONVERSION_WORDS = frozenset(FORMAT_ALIASES) | frozenset(
    """ggml llamacpp llama cpp quant quantized quantization quants quantisation
    converted conversion optimized optimised compatible weights safetensors fp bf f
    int q k m s l xl xxs xs iq i ud bpw bit bits g gs group size imatrix imat static
    dynamic hf cpu gpu cuda npu xpu ov web v model models exl exllama auto runtime lm
    vlm bnb nl w a x actorder true false desc act sym asym triton directml webgpu mxfp
    nvfp nf autoround round sharded qat pte
    basalt stq strata ninfer mtp block mixed b blackwell rtx gb quark rocmfp gsq rco exlr""".split()
)


# Suffixes on tracked models.csv checkpoints that indicate a first-party
# low-precision build rather than the full-precision (BF16/FP16) upstream weights.
QUANT_PARENT_SUFFIX = re.compile(
    r"[-_.](?:fp8|fp4|nvfp4|mxfp4|mxfp8)(?:[-_.](?:dynamic|static|block))?$",
    re.IGNORECASE,
)
NON_QUANT_SUFFIX = re.compile(r"[-_.](?:bf16|fp16)$", re.IGNORECASE)


# Large converters that publish conversions only under the parent's own name. The
# Hub defaults their base-model relation to "finetune" when a repository has no
# recognized quantization tag, and many of their older cards declare no base
# model at all, so the quantized-children query misses them.
CONVERTER_ORGS = (
    "amd",
    "AngelSlim",
    "bartowski",
    "casperhansen",
    "ggml-org",
    "hugging-quants",
    "litert-community",
    "lmstudio-community",
    "mlx-community",
    "Mungert",
    "nm-testing",
    "nvidia",
    "onnx-community",
    "OpenVINO",
    "RedHatAI",
    "TechxGenus",
    "TheBloke",
    "unsloth",
)
_CONVERTERS = frozenset(org.casefold() for org in CONVERTER_ORGS)
# Parts of a name that distinguish builds, dated snapshots or bundled draft
# models of one checkpoint rather than different models.
SAME_CHECKPOINT_SUFFIX = re.compile(
    r"[-_.](?:fp8|fp4|nvfp4|mxfp4|mxfp8|int4|bf16|fp16|assistant|mtp|dflash\d*|\d{4})$", re.IGNORECASE
)


class CatalogError(ValueError):
    pass


def _compact(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def canonical_parent(parent_id: str, canonical: dict[str, str]) -> str:
    """Resolve a quantized parent checkpoint to its non-quantized sibling in
    models.csv when one exists (e.g., an FP8/MXFP4 default repo with a -BF16
    sibling, or a -FP8 repo with a -BF16 or unsuffixed non-quant sibling)."""
    key = parent_id.casefold()
    resolved = canonical.get(key, parent_id)
    stem = QUANT_PARENT_SUFFIX.sub("", resolved)
    if not NON_QUANT_SUFFIX.search(stem) and "bitnet" not in stem.casefold():
        for suffix in ("-bf16", "_bf16", "-fp16", "_fp16"):
            candidate = canonical.get((stem + suffix).casefold())
            if candidate and candidate.casefold() != key:
                return candidate
    if stem != resolved and stem.casefold() in canonical:
        return canonical[stem.casefold()]
    return resolved


def read_model_ids(path: Path) -> list[str]:
    with path.open(newline="") as handle:
        return [row["modelId"] for row in csv.DictReader(handle)]


def load_regions(path: Path = REGIONS_PATH) -> dict[str, str]:
    with path.open(newline="") as handle:
        return {row["hf_org"].casefold(): row["region"] for row in csv.DictReader(handle)}


def load_overrides(path: Path = OVERRIDES_PATH) -> dict:
    overrides = json.loads(path.read_text())
    if set(overrides) != {"aliases", "include", "exclude"}:
        raise CatalogError("Overrides need exactly aliases, include and exclude")
    return overrides


def detect_formats(model: dict) -> list[str]:
    """Formats evidenced by library, tags, quantization config or file names."""
    found = set()
    for value in [model.get("library_name") or "", *model.get("tags", [])]:
        if value.casefold() in FORMAT_ALIASES:
            found.add(FORMAT_ALIASES[value.casefold()])
    quant = (model.get("config") or {}).get("quantization_config") or {}
    method = quant.get("quant_method") if isinstance(quant, dict) else None
    if isinstance(method, str) and method.casefold() in FORMAT_ALIASES:
        found.add(FORMAT_ALIASES[method.casefold()])
    for filename in model.get("siblings", []):
        lower = filename.casefold()
        if lower.endswith(".gguf"):
            found.add("gguf")
        elif lower.endswith(".onnx"):
            found.add("onnx")
        elif lower.endswith(".exl3"):
            found.add("exl3")
        elif lower.endswith((".litertlm", ".tflite")):
            found.add("litert")
        elif lower.endswith(".pte"):
            # PyTorch ExecuTorch on-device program.
            found.add("executorch")
        elif lower.endswith((".basalt", ".strata", ".ninfer")):
            # Single-file packs for local inference engines.
            found.add(lower.rsplit(".", 1)[1])
        elif re.search(r"(^|/)openvino[^/]*\.xml$", lower):
            found.add("openvino")
    return [fmt for fmt in FORMATS if fmt in found]


def base_models(model: dict, aliases: dict[str, str]) -> tuple[set[str], set[str]]:
    """Declared base checkpoints (alias-resolved) and base-model relations."""
    bases, relations = set(), set()
    for tag in model.get("tags", []):
        if tag.startswith("base_model:"):
            value = tag.removeprefix("base_model:")
            if value.count(":") == 1:
                relation, value = value.split(":")
                relations.add(relation.casefold())
            bases.add(value)
    card = model.get("card_data") or {}
    card_bases = card.get("base_model") or []
    bases.update([card_bases] if isinstance(card_bases, str) else card_bases)
    if isinstance(card.get("base_model_relation"), str):
        relations.add(card["base_model_relation"].casefold())
    folded = {key.casefold(): value for key, value in aliases.items()}
    return {folded.get(base.casefold(), base).casefold() for base in bases}, relations


def same_checkpoint(model_id: str, other_id: str) -> bool:
    """Whether two ids are builds, dated snapshots or bundled drafters of one model."""

    def stem(value: str) -> str:
        value = value.casefold()
        while (shorter := SAME_CHECKPOINT_SUFFIX.sub("", value)) != value:
            value = shorter
        return value

    return stem(model_id) == stem(other_id)


def is_converter(model_id: str) -> bool:
    return model_id.split("/")[0].casefold() in _CONVERTERS


def name_preserves_parent(model_id: str, parent_id: str, *, declared: bool = False) -> bool:
    """The parent's name survives, surrounded only by conversion modifiers.

    When the repository declares this parent (``declared``), its name may also
    drop parts that converters routinely omit: the chat suffix, NVIDIA's name
    prefix, and the "-unquantized"/"-transformers" suffix of QAT source weights.
    """
    org, name = model_id.split("/", 1)
    # Cards sometimes declare legacy IDs with no organization, such as "gpt2".
    parent_org, _, parent_name = parent_id.rpartition("/")
    compact = _compact(name)
    # Converters often drop the Transformers "-hf" suffix, "-BF16"/"-FP16", and the Meta- prefix.
    candidates = [
        parent_name,
        re.sub(r"[._-]hf$", "", parent_name, flags=re.IGNORECASE),
        re.sub(r"[._-](?:bf16|fp16)$", "", parent_name, flags=re.IGNORECASE),
    ]
    if parent_org.casefold() == "meta-llama":
        candidates.append(re.sub(r"^meta[._-]", "", candidates[1], flags=re.IGNORECASE))
    if declared:
        qat = re.sub(r"[._-](?:q4_0-)?(?:unquantized|transformers)$", "", parent_name, flags=re.IGNORECASE)
        candidates.append(qat)
        candidates.append(re.sub(r"^nvidia[._-]", "", candidates[2], flags=re.IGNORECASE))
        candidates.append(re.sub(r"[._-](?:it|instruct|chat|pt)$", "", candidates[2], flags=re.IGNORECASE))
    parent = next((_compact(c) for c in candidates if _compact(c) and _compact(c) in compact), None)
    if parent is None:
        return False
    # Map the compact match back onto the original name to recover its modifiers.
    lowered = name.casefold()
    positions = [i for i, char in enumerate(lowered) if char.isascii() and char.isalnum()]
    start = compact.index(parent)
    before = lowered[: positions[start]]
    after = lowered[positions[start + len(parent) - 1] + 1 :]
    allowed = CONVERSION_WORDS | set(re.findall(r"[a-z]+", org.casefold() + " " + parent_org.casefold()))
    return all(token in allowed for token in re.findall(r"[a-z]+", before + " " + after))


def best_parent(model_id: str, matches: list[str]) -> str:
    """The most specific parent the name supports; makers win over community mirrors."""
    named = [p for p in matches if name_preserves_parent(model_id, p, declared=True)] or matches
    return max(named, key=lambda p: (len(p.split("/")[-1]), "community" not in p.split("/")[0]))


def rejection(model: dict, parent_id: str, aliases: dict[str, str]) -> str | None:
    """Why a quantized child of parent_id is not a conversion-only local copy."""
    if not detect_formats(model):
        return "no_format_evidence"
    bases, relations = base_models(model, aliases)
    # Older first-party releases often declare no base model; their name and
    # publisher still identify the parent (checked below).
    official = model["id"].split("/")[0].casefold() == parent_id.split("/")[0].casefold()
    converter = is_converter(model["id"])
    if not bases:
        if not (official or converter):
            return "not_single_parent"
    elif parent_id.casefold() not in bases or not all(same_checkpoint(b, parent_id) for b in bases):
        return "not_single_parent"
    # With several builds declared, the name says which one is the parent.
    if len(bases) > 1 and best_parent(model["id"], sorted(bases)) != parent_id.casefold():
        return "names_another_parent"
    explicit = (model.get("card_data") or {}).get("base_model_relation")
    # The Hub infers "finetune" when a converter's card declares no relation.
    inferred = {"finetune"} if converter and not explicit else set()
    if relations - {"quantized"} - inferred:
        return "modified_relation"
    name = model["id"].split("/", 1)[1].casefold()
    parent_name = parent_id.split("/", 1)[1].casefold()
    added = set(re.findall(r"[a-z]+", name)) - set(re.findall(r"[a-z]+", parent_name))
    if added & set(MODIFICATION_WORDS) or {t.casefold() for t in model.get("tags", [])} & MODIFICATION_TAGS:
        return "modified_name_or_tag"
    if (explicit != "quantized" or len(bases) > 1) and not name_preserves_parent(model["id"], parent_id, declared=bool(bases)):
        return "name_not_corroborated"
    return None


def admitted(model: dict, parent_id: str) -> bool:
    official = model["id"].split("/")[0].casefold() == parent_id.split("/")[0].casefold()
    return official or (model.get("downloads_all_time") or 0) >= MIN_LIFETIME_DOWNLOADS


def _created(value) -> str:
    if not value:
        return ""
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).date().isoformat()
    return date.isoformat(value)


def declared_parent(model: dict, parent_id: str, canonical: dict[str, str], aliases: dict[str, str]) -> str:
    """Of several declared builds or snapshots, the one the repository's name matches.

    The Hub may tag, or the query may reach first, a different one of them.
    """
    bases, _ = base_models(model, aliases)
    if len(bases) < 2:
        return parent_id
    best = best_parent(model["id"], sorted(bases))
    return canonical.get(best, parent_id)


def build_rows(
    candidates: Iterable[tuple[str, dict]],
    parents: list[str],
    excluded: set[str],
    regions: dict[str, str],
    overrides: dict,
) -> list[dict]:
    """candidates: (parent_id, model) pairs from the quantized-children query."""
    canonical = {pid.casefold(): pid for pid in parents}
    includes = {key.casefold(): value for key, value in overrides["include"].items()}
    excludes = {key.casefold() for key in overrides["exclude"]} | {e.casefold() for e in excluded}
    rows = {}
    for parent_id, model in candidates:
        key = model["id"].casefold()
        if key in excludes or key in rows:
            continue
        reviewed = key in includes
        if reviewed:
            parent_id = canonical_parent(canonical[includes[key]["parent"].casefold()], canonical)
            formats = includes[key].get("formats") or detect_formats(model)
        elif rejection(model, parent_id := declared_parent(model, parent_id, canonical, overrides["aliases"]),
                       overrides["aliases"]):
            continue
        else:
            parent_id = canonical_parent(parent_id, canonical)
            formats = detect_formats(model)
        # Reviewed includes skip the download floor, which only gates automatic discovery.
        if not formats or not (reviewed or admitted(model, parent_id)):
            continue
        org, name = model["id"].split("/", 1)
        parent_org = parent_id.split("/")[0]
        rows[key] = {
            "org": org,
            "model": name,
            "modelId": model["id"],
            "parent_model_id": parent_id,
            "parent_org": parent_org,
            "parent_region": regions[parent_org.casefold()],
            "local_formats": ";".join(formats),
            "created_at": _created(model.get("created_at")),
        }
    return sorted(rows.values(), key=lambda row: (row["modelId"].casefold(), row["modelId"]))


def keep_logged(rows: list[dict], logged: list[dict], parents: list[str], excluded: set[str], overrides: dict) -> list[dict]:
    """Logged rows are final: later edits to a repository never reclassify or drop it.

    Only our own decisions change one: an override, or a catalog change that makes
    the repository tracked itself or its parent untracked.
    """
    canonical = {pid.casefold(): pid for pid in parents}
    includes = {key.casefold() for key in overrides["include"]}
    dropped = {key.casefold() for key in overrides["exclude"]} | {e.casefold() for e in excluded}
    merged = {row["modelId"].casefold(): row for row in rows}
    for row in logged:
        key, parent = row["modelId"].casefold(), row["parent_model_id"].casefold()
        if key in dropped or parent not in canonical or (key in includes and key in merged):
            continue
        kept = canonical_parent(canonical[parent], canonical)
        merged[key] = {**row, "parent_model_id": kept}
    return sorted(merged.values(), key=lambda row: (row["modelId"].casefold(), row["modelId"]))


def read_logged(path: Path = CATALOG_PATH) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_catalog(rows: list[dict], path: Path = CATALOG_PATH) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate_catalog(
    path: Path, parents: list[str], tracked: list[str], regions: dict[str, str],
    formats: tuple[str, ...] = FORMATS, formats_required: bool = True,
) -> list[dict]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise CatalogError(f"{path}: expected columns {','.join(COLUMNS)}")
        rows = list(reader)
    canonical = {pid.casefold(): pid for pid in parents}
    tracked_keys = {mid.casefold() for mid in tracked}
    keys = [(row["modelId"].casefold(), row["modelId"]) for row in rows]
    if keys != sorted(keys) or len({k for k, _ in keys}) != len(keys):
        raise CatalogError(f"{path}: rows must be unique and sorted by modelId")
    for line, row in enumerate(rows, start=2):
        model_id, parent_id = row["modelId"], row["parent_model_id"]
        preferred_parent = canonical_parent(parent_id, canonical) if parent_id.casefold() in canonical else parent_id
        problems = [
            f"{row['org']}/{row['model']} != modelId" if f"{row['org']}/{row['model']}" != model_id else "",
            "already tracked" if model_id.casefold() in tracked_keys else "",
            "parent not in models.csv" if parent_id.casefold() not in canonical else "",
            f"parent should be non-quantized sibling {preferred_parent}"
            if preferred_parent.casefold() != parent_id.casefold()
            else "",
            "parent_org mismatch" if parent_id.split("/")[0] != row["parent_org"] else "",
            "parent_region mismatch"
            if regions.get(row["parent_org"].casefold()) != row["parent_region"]
            else "",
            "unknown or unordered formats"
            if (formats_required or row["local_formats"])
            and [f for f in formats if f in row["local_formats"].split(";")]
            != row["local_formats"].split(";")
            else "",
            "bad created_at" if row["created_at"] and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["created_at"]) else "",
        ]
        if any(problems):
            raise CatalogError(f"{path}:{line}: {model_id}: {'; '.join(p for p in problems if p)}")
    return rows


def _to_dict(info) -> dict:
    return {
        "id": info.id,
        "tags": list(info.tags or []),
        "library_name": info.library_name,
        "downloads_all_time": getattr(info, "downloads_all_time", None),
        "created_at": info.created_at,
        "card_data": {
            key: info.card_data.get(key) for key in ("base_model", "base_model_relation")
        }
        if info.card_data
        else {},
        "config": info.config or {},
        "siblings": [s.rfilename for s in info.siblings or []],
    }


LISTING_FIELDS = ("tags", "library_name", "downloadsAllTime", "createdAt", "cardData")


class Hub:
    """Hugging Face reads that wait out the Hub's five-minute rate-limit windows."""

    def __init__(self) -> None:
        import logging

        from huggingface_hub import HfApi

        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)  # malformed model-index noise
        self.api = HfApi()

    def _patient(self, call):
        from huggingface_hub.errors import HfHubHTTPError

        for attempt in range(12):
            try:
                return call()
            except HfHubHTTPError as exc:
                if exc.response is None or exc.response.status_code != 429 or attempt == 11:
                    raise
                print("  rate limited; waiting a minute", file=sys.stderr)
                time.sleep(60)

    def listing(self, **query) -> list:
        return self._patient(lambda: list(self.api.list_models(expand=list(LISTING_FIELDS), **query)))

    def details(self, model_id: str, *extra: str) -> dict:
        return _to_dict(self._patient(lambda: self.api.model_info(model_id, expand=[*LISTING_FIELDS, *extra])))


def fetch_candidates(parents: list[str], overrides: dict) -> list[tuple[str, dict]]:
    """Quantized children of each parent (and its renamed aliases), plus
    first-party repositories named as conversions of a parent."""
    hub = Hub()
    listing = hub.listing
    names = {parent: [parent] for parent in parents}
    canonical = {pid.casefold(): pid for pid in parents}
    for alias, target in overrides["aliases"].items():
        if target.casefold() in canonical:
            names[canonical[target.casefold()]].append(alias)
    candidates = []
    for index, parent in enumerate(parents, start=1):
        for name in names[parent]:
            listed = listing(filter=f"base_model:quantized:{name}")
            candidates.extend((parent, _to_dict(info)) for info in listed)
        if index % 100 == 0:
            print(f"  {index}/{len(parents)} parents, {len(candidates)} children", file=sys.stderr)
    # First-party conversions published before base_model tagging existed are
    # found by name among each parent organization's own repositories.
    by_org: dict[str, list[str]] = {}
    for parent in parents:
        by_org.setdefault(parent.split("/")[0], []).append(parent)
    for org, org_parents in sorted(by_org.items()):
        for info in listing(author=org):
            if info.id.casefold() in canonical:
                continue
            matches = [p for p in org_parents if name_preserves_parent(info.id, p)]
            if matches:
                candidates.append((max(matches, key=len), _to_dict(info)))
    # Popular conversions by known converters that the Hub does not record as
    # quantized children: resolve the declared parent, or else the parent's name.
    aliases = {key.casefold(): value.casefold() for key, value in overrides["aliases"].items()}
    seen = {model["id"].casefold() for _, model in candidates}
    for org in CONVERTER_ORGS:
        for info in listing(author=org):
            key = info.id.casefold()
            if key in seen or key in canonical or (info.downloads_all_time or 0) < MIN_LIFETIME_DOWNLOADS:
                continue
            model = _to_dict(info)
            bases, _ = base_models(model, aliases)
            if bases:
                matches = [canonical[base] for base in sorted(bases) if base in canonical]
            else:
                matches = [p for p in parents if name_preserves_parent(info.id, p)]
            if matches:
                candidates.append((best_parent(info.id, matches), model))
    # Reviewed includes may lack the quantized tag; fetch them directly.
    for model_id in overrides["include"]:
        candidates.append(("", hub.details(model_id)))
    # Tags miss some formats (EXL3, ONNX, quant configs); look closer only at
    # repositories that would otherwise be admitted. Logged rows are final.
    logged = {row["modelId"].casefold() for row in read_logged()}
    for position, (parent, model) in enumerate(candidates):
        if model["id"].casefold() in logged:
            continue
        if parent and not detect_formats(model) and admitted(model, parent):
            candidates[position] = (parent, hub.details(model["id"], "config", "siblings"))
    return candidates


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--validate", action="store_true", help="check the committed CSV only")
    parser.add_argument("--output", type=Path, default=CATALOG_PATH)
    args = parser.parse_args(argv)
    parents = read_model_ids(MODELS_PATH)
    tracked = parents + read_model_ids(EXTRA_MODELS_PATH)
    regions = load_regions()
    try:
        if not args.validate:
            overrides = load_overrides()
            candidates = fetch_candidates(parents, overrides)
            rows = build_rows(candidates, parents, set(tracked), regions, overrides)
            write_catalog(keep_logged(rows, read_logged(), parents, set(tracked), overrides), args.output)
        rows = validate_catalog(args.output, parents, tracked, regions)
    except CatalogError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{args.output.name}: {len(rows)} local conversions of {len({r['parent_model_id'] for r in rows})} parents")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
