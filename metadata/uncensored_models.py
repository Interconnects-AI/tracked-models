# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "huggingface_hub>=1,<2",
# ]
# ///
"""Generate and validate uncensored-models.csv.

Uncensored and abliterated derivatives of models.csv checkpoints: repositories
whose name or author tags say the model's refusals were removed. local-models.csv
excludes them because the weights are modified, so the two lists never overlap.
Rows cover full weights and quantized copies, and are credited to the original
model maker. Like local rows, a row is final once logged.

    uv run metadata/uncensored_models.py            # add new repositories from the Hub
    python metadata/uncensored_models.py --validate # check the committed CSV (no network)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import local_models as local  # noqa: E402

CATALOG_PATH = local.REPO_ROOT / "uncensored-models.csv"
OVERRIDES_PATH = local.REPO_ROOT / "metadata" / "uncensored_models_overrides.json"

MARKER = re.compile(
    r"uncensor|abliterat|ablit(?![a-z])|ablated|obliterat|heretic|decensor|derestrict|unfiltered|unrestricted"
    r"|(?<![a-z])crack(?![a-z])",
    re.IGNORECASE,
)
# Tags and name searches that surface them; MARKER then decides.
QUERY_TAGS = ("uncensored", "abliterated", "abliteration", "heretic", "decensored", "obliterated", "unrestricted")
QUERY_WORDS = ("uncensored", "abliterated", "heretic", "decensored", "obliterated", "derestricted", "unfiltered",
               "unrestricted", "crack")
QUERY_LIMIT = 3000
# Not standalone language models.
NOT_A_MODEL = re.compile(r"(?:^|[-_.])(?:lora|qlora|adapter|dflash\d*|dspark|speculator|embedding|reranker"
                         r"|text-?encoder|steering-(?:matrix|vector)|control-vector)(?:$|[-_.])", re.IGNORECASE)
MAX_LINEAGE = 5
# Plain FP8/FP4 checkpoints are not conversions in local-models.csv terms, but
# here they must not pass for full weights.
FORMATS = (*local.FORMATS, "fp8", "fp4")


def is_uncensored(model: dict) -> bool:
    """Whether the name or an author tag (not a base_model/dataset reference) says so."""
    own_tags = [tag for tag in model.get("tags", []) if ":" not in tag]
    return any(MARKER.search(text) for text in [model["id"].split("/", 1)[1], *own_tags])


def detect_formats(model: dict) -> list[str]:
    """local-models.csv formats, else plain FP8/FP4; empty means full weights."""
    if formats := local.detect_formats(model):
        return formats
    quant = (model.get("config") or {}).get("quantization_config") or {}
    evidence = f"{model['id'].split('/', 1)[1]}-{quant.get('quant_method', '')}"
    return [fmt for fmt in ("fp8", "fp4") if re.search(rf"(?<![a-z]){fmt}(?![a-z0-9])", evidence, re.IGNORECASE)]


def named_parent(model_id: str, parents: list[str]) -> str | None:
    """The longest tracked checkpoint name contained in the repository's name."""
    name = local._compact(model_id.split("/", 1)[1])
    matches = []
    for parent in parents:
        short = re.sub(r"[._-](?:hf|bf16|fp16)$", "", parent.split("/", 1)[1], flags=re.IGNORECASE)
        compact = local._compact(short)
        # Require a size or version, so "phi" or "falcon" alone never matches.
        if len(compact) >= 6 and re.search(r"\d", compact) and re.search(re.escape(compact) + r"(?!\d)", name):
            matches.append((len(compact), "community" not in parent.split("/")[0], parent))
    return max(matches)[2] if matches else None


def resolve_parent(
    model: dict,
    parents: list[str],
    aliases: dict[str, str],
    lookup: Callable[[str], dict | None],
) -> str | None:
    """Follow declared base models up to a models.csv checkpoint, else use the name.

    Most quantized copies declare the uncensored weights as their base, and those
    declare the original. Merges of different makers' models have no single parent.
    """
    canonical = {pid.casefold(): pid for pid in parents}
    frontier, seen, found = [model], {model["id"].casefold()}, set()
    for _ in range(MAX_LINEAGE):
        following = []
        for current in frontier:
            for base in sorted(local.base_models(current, aliases)[0]):
                if base in seen:
                    continue
                seen.add(base)
                if base in canonical:
                    found.add(canonical[base])
                elif (ancestor := lookup(base)) is not None:
                    following.append(ancestor)
        frontier = following
        if not frontier:
            break
    if len({parent.split("/")[0] for parent in found}) > 1:
        return None
    if found:
        best = named_parent(model["id"], sorted(found)) or max(sorted(found), key=len)
    else:
        best = named_parent(model["id"], parents)
    return local.canonical_parent(best, canonical) if best else None


def load_overrides(path: Path = OVERRIDES_PATH) -> dict:
    overrides = json.loads(path.read_text())
    return {"aliases": local.load_overrides()["aliases"], **overrides}


def build_rows(models: list[dict], parents: list[str], excluded: set[str], regions: dict[str, str],
               overrides: dict, lookup: Callable[[str], dict | None]) -> list[dict]:
    canonical = {pid.casefold(): pid for pid in parents}
    includes = {key.casefold(): value for key, value in overrides["include"].items()}
    skipped = {key.casefold() for key in overrides["exclude"]} | {e.casefold() for e in excluded}
    rows = {}
    for model in models:
        key = model["id"].casefold()
        if key in rows or key in skipped:
            continue
        if key in includes:
            parent = canonical[includes[key]["parent"].casefold()]
        else:
            if (not is_uncensored(model) or NOT_A_MODEL.search(model["id"])
                    or (model.get("downloads_all_time") or 0) < local.MIN_LIFETIME_DOWNLOADS):
                continue
            parent = resolve_parent(model, parents, overrides["aliases"], lookup)
        if parent is None:
            print(f"  no tracked parent: {model['id']} ({model.get('downloads_all_time')})", file=sys.stderr)
            continue
        org, name = model["id"].split("/", 1)
        parent_org = parent.split("/")[0]
        rows[key] = {
            "org": org, "model": name, "modelId": model["id"],
            "parent_model_id": parent, "parent_org": parent_org,
            "parent_region": regions[parent_org.casefold()],
            # Empty means full, unquantized weights.
            "local_formats": ";".join(detect_formats(model)),
            "created_at": local._created(model.get("created_at")),
        }
    return sorted(rows.values(), key=lambda row: (row["modelId"].casefold(), row["modelId"]))


def generate(parents: list[str], excluded: set[str], regions: dict[str, str], overrides: dict,
             logged: list[dict]) -> list[dict]:
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    hub = local.Hub()
    done = {row["modelId"].casefold() for row in logged}
    listed: dict[str, dict] = {}
    queries = [{"filter": tag} for tag in QUERY_TAGS] + [{"search": word} for word in QUERY_WORDS]
    for query in queries:
        for info in hub.listing(sort="downloads", limit=QUERY_LIMIT, **query):
            listed.setdefault(info.id.casefold(), local._to_dict(info))
    listed.update((key.casefold(), hub.details(key)) for key in overrides["include"])
    known = dict(listed)

    def lookup(model_id: str) -> dict | None:
        if model_id not in known:
            try:
                known[model_id] = hub.details(model_id)
            except (RepositoryNotFoundError, GatedRepoError):
                known[model_id] = None
        return known[model_id]

    includes = {key.casefold() for key in overrides["include"]}
    fresh = []
    for key, model in listed.items():
        if key in done or key in excluded:
            continue
        qualifies = is_uncensored(model) and (model["downloads_all_time"] or 0) >= local.MIN_LIFETIME_DOWNLOADS
        if key in includes or qualifies:
            # Untagged GGUF files and quantization configs only show up here.
            fresh.append(model if local.detect_formats(model) else hub.details(model["id"], "config", "siblings"))
    print(f"  {len(listed)} listed, {len(fresh)} new above the download floor", file=sys.stderr)
    rows = build_rows(fresh, parents, excluded, regions, overrides, lookup)
    return local.keep_logged(rows, logged, parents, excluded, overrides)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--validate", action="store_true", help="check the committed CSV only")
    parser.add_argument("--output", type=Path, default=CATALOG_PATH)
    args = parser.parse_args(argv)
    parents = local.read_model_ids(local.MODELS_PATH)
    tracked = [*parents, *local.read_model_ids(local.EXTRA_MODELS_PATH), *local.read_model_ids(local.CATALOG_PATH)]
    regions = local.load_regions()
    try:
        if not args.validate:
            rows = generate(parents, {mid.casefold() for mid in tracked}, regions, load_overrides(),
                            local.read_logged(CATALOG_PATH))
            local.write_catalog(rows, args.output)
        rows = local.validate_catalog(args.output, parents, tracked, regions, FORMATS, formats_required=False)
    except local.CatalogError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{args.output.name}: {len(rows)} uncensored derivatives of {len({r['parent_model_id'] for r in rows})} parents")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
