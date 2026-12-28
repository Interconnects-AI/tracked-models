# Tracked Models

The core HuggingFace models used to track metrics for [The ATOM Project](https://www.atomproject.ai/).

## Files

### `models.csv` (primary list)

The main tracked model list. These are the core frontier models used in ATOM Project charts and analysis.

### `extra_models.csv` (secondary list)

A secondary list of models that are tracked but not yet included in the main charts. These are candidates for promotion to `models.csv` in the future. Useful for broader ecosystem analysis, coverage of niche orgs, and filling gaps in existing org catalogs.

**Domain-specific fine-tunes** (such as healthcare/medical, finance, legal, or narrow vertical/task adaptations like `LingSante`, `BioGPT`, `EXAONE-Path`, or `-Extract` variants) belong in `extra_models.csv` rather than `models.csv` so the primary list stays focused on general-purpose core models.

**New orgs in extra list**: AI-MO, AIDC-AI, apple, bigcode, CohereLabs, docling-project, GSAI-ML, h2oai, ibm-research, IFM, InfiX-ai, LGAI-EXAONE, LiquidAI, llm-jp, marin-community, nex-agi, opendatalab, OpenHands, openvla, Salesforce, state-spaces, swiss-ai, TinyLlama, typhoon-ai, yandex

**Existing orgs with additional models**: allenai, arcee-ai, facebook, google, microsoft, Qwen, XingChen-AGI

### `local-models.csv` (local conversions)

Conversion-only local copies (GGUF, MLX, AWQ, GPTQ, ONNX, LiteRT, ExecuTorch, ModelOpt/NVFP4,
Basalt, NInfer, Strata, …) of
`models.csv` checkpoints, from first-party and community publishers. Each row names
its parent checkpoint, the parent's organization and region (local downloads are
credited to the original model maker, never the converter), its formats, and its
creation date. Fine-tuned, pruned, merged and other modified descendants are
excluded. Repositories already in `models.csv` or `extra_models.csv` are left out,
so totals are never double counted. This list does not change the primary or
secondary lists.

A repository is included when the Hugging Face Hub records it as a quantized child
of one `models.csv` parent, it has format evidence (library, tag, quantization
config or file type), and its name keeps the parent's name with only conversion
modifiers (including `qat` and `mtp`). A name may drop `-it`/`-instruct`/`-pt` or
NVIDIA's `NVIDIA-` prefix when the card declares the parent. Cards that list several
builds or dated snapshots of one model are credited to the one the name matches.
Dated snapshots (e.g. DeepSeek's `-1017` and `-1214`) are otherwise separate parents,
and a conversion that names a snapshot is always credited to that snapshot. When
the name and card disagree, a reviewed include follows the card. First-party releases, and the known converters in `CONVERTER_ORGS` in
`metadata/local_models.py`, may lack a declared parent; those converters are also
read directly, because the Hub labels some of their conversions as fine-tunes. It must also be published by the parent organization or have
at least 100K lifetime downloads. A repository is
classified once, from its card when it is logged. Later edits to the card or files never
reclassify or remove it; only a reviewed override or a change to our own model lists does.
[`metadata/local_models_overrides.json`](metadata/local_models_overrides.json)
holds reviewed exceptions: repository renames, conversions the Hub doesn't tag
or that are manually added below the download floor (reviewed includes skip it),
and modified descendants that look like conversions. The **Sync local and
uncensored models** workflow regenerates the list every Tuesday, the day after the
model sync, and opens a review PR listing added and removed repositories. To
regenerate it by hand, run `uv run metadata/local_models.py` (it needs `HF_TOKEN`
for rate limits); CI runs `python metadata/local_models.py --validate`.

### `uncensored-models.csv` (uncensored derivatives)

Community derivatives of `models.csv` checkpoints with the refusals removed
("abliterated", "uncensored", "heretic" and similar). The weights are modified, so
they are different models: `local-models.csv` excludes them, the lists never
overlap, and they count toward none of the main or local totals.

A repository is included when its name or author tags carry one of those markers,
it has at least 100K lifetime downloads, and its declared base models (followed up
to five levels, with the name as a fallback) lead to one `models.csv` parent. Full
weights and quantized copies are both listed; an empty `local_formats` means full
weights. Fine-tunes and merges count if they carry the marker. Text encoders for
image or video generators, adapters and steering vectors do not. Downloads are
credited to the original model maker, and rows are final once logged, as in
`local-models.csv`.
[`metadata/uncensored_models_overrides.json`](metadata/uncensored_models_overrides.json)
holds reviewed exceptions. The Tuesday local-models workflow updates this list in
the same review PR. To update it by hand, run `uv run metadata/uncensored_models.py`.

### `arxiv_models.csv` (research-paper mentions)

A separate family-level list for tracking model mentions in arXiv papers. Unlike
`models.csv` and `extra_models.csv`, its rows describe model families rather
than downloadable checkpoints. Inclusion here does not promote a model into the
download-tracking lists.

The list contains 42 curated historical families and five additional families
tracked only in new daily scans: Muse Glimmer, Inkling, Laguna, Apertus, and
Marin. The scanner's frozen historical taxonomy still contains all 51 raw
families; this CSV is an intentionally curated view, not a one-row-per-family
copy of that source taxonomy. Future-only families are not backfilled into old
papers and do not appear in the featured public chart unless separately
promoted. Apertus is published by Swiss AI; Marin is published by the Marin
community in collaboration with Open Athena. See
[the original request](https://github.com/Interconnects-AI/tracked-models/issues/38).

The `olmo` row uses the preferred **OLMo** display label as an umbrella for the
AI2-published OLMo, Tulu, and Molmo model families. LLaVA, Vicuna, Alpaca,
OpenLLaMA, RWKV, LLaDA, and CogVLM/CogVideo are intentionally omitted from
this curated list, but remain intact in the frozen raw taxonomy and historical
source data. TinyLlama is not attributed to Meta's Llama family. Tencent-
qualified Hy2 and Hy3 names are illustrative Hunyuan-lineage aliases.

| Column | Description |
|--------|-------------|
| `family_id` | Stable family identifier shared with the arXiv scanner or future-only watchlist |
| `label` | Human-readable model-family name |
| `hf_org` | Official Hugging Face provider namespace when available; otherwise blank |
| `access_class` | `open_weight_family` or `proprietary` |
| `tracking_scope` | `historical_and_daily` for a curated historical family, or `future_only` for new-paper monitoring |
| `aliases` | Semicolon-separated illustrative names, not the executable matching rules |

Historical family definitions come from the scanner's
[canonical taxonomy](https://github.com/Interconnects-AI/arxiv-model-mentions/blob/main/arxiv_mentions_lib/arxiv_model_families.json).
Prospective matching rules are maintained separately in the dashboard's
[future-only arXiv watchlist](https://github.com/Interconnects-AI/dashboard/blob/main/pipeline/arxiv_emerging_families.json).
Provider-qualified and model-specific aliases prevent ambiguous ordinary words
from being counted as research-paper model mentions.

The `hf_org` column identifies the primary family publisher. Historical aliases
describe the curated presentation intent, including the OLMo umbrella and
prospective Hunyuan names; they are not guaranteed to mirror every executable
alias in the frozen scanner. Editing this informational CSV does not change
live matching, raw taxonomy membership, or previously calculated charts;
changing those requires separately reviewed scanner or dashboard updates.

### `metadata/`

Curated, project-neutral model metadata for reuse across analysis projects:

- `model_parameters.csv`: canonical total/active parameter counts, MoE classification, and concise notes.
- `validate_model_parameters.py`: validator for `model_parameters.csv`.
- `organization_regions.csv`: canonical ATOM region buckets for exact Hugging Face organization namespaces, including explicit `unknown` classifications.
- `local_models.py`, `local_models_overrides.json`: generator, validator, and reviewed exceptions for `local-models.csv`.
- `uncensored_models.py`, `uncensored_models_overrides.json`: the same for `uncensored-models.csv`.
- `release_date_corrections.csv`: public release-date corrections for models whose Hugging Face `created_at` differs from the actual release date.

Legacy values remain usable and are labeled `Legacy data; not recently
reviewed.` in notes. Supporting links belong in the correction issue or pull
request history rather than the CSV. See
[`metadata/README.md`](metadata/README.md) for the contract and correction
workflow.

### `policy/` and the weekly sync

The **Sync Hugging Face tracked models** workflow runs `sync_hf_models.py` every
Monday. It lists the repositories created in the last 45 days in each
organization that already has a row in `models.csv` or `extra_models.csv`, and
classifies the ones in neither list with
[`policy/model_policy.yml`](policy/model_policy.yml): a family match is added, a
rejected format or task is dropped, and anything else in scope is listed for
manual review in the pull request.

The window is 45 days because labs often create a repository weeks before they
publish it. The sync keeps no record of what it has raised, so a review
candidate nobody adds is listed again each week until it leaves the window; the
creation date beside each candidate shows which are new. A pull request opens
whenever there is something to add or review.

The sync also follows tracked repositories that were renamed or moved to another
namespace: it adds the new id beside the old row, which stays for its download
history, and reports repositories that are no longer on the Hub without removing
them. A new namespace needs a row in `metadata/organization_regions.csv`, and a
block in the policy file if its releases should be added automatically.

## Format

The primary and secondary model-list CSV files share the same three columns:

| Column | Description |
|--------|-------------|
| `org` | HuggingFace organization/user |
| `model` | Model name |
| `modelId` | Full model identifier (`org/model`) |

## Usage

```bash
# Fetch the primary list
curl -s https://raw.githubusercontent.com/Interconnects-AI/tracked-models/main/models.csv

# Fetch the extra list
curl -s https://raw.githubusercontent.com/Interconnects-AI/tracked-models/main/extra_models.csv

# Fetch the arXiv model-family list
curl -s https://raw.githubusercontent.com/Interconnects-AI/tracked-models/main/arxiv_models.csv

# Combine both lists (skip extra header)
curl -s https://raw.githubusercontent.com/Interconnects-AI/tracked-models/main/models.csv > all_models.csv
curl -s https://raw.githubusercontent.com/Interconnects-AI/tracked-models/main/extra_models.csv | tail -n +2 >> all_models.csv

# Fetch local conversions (a separate cohort; do not add to main totals)
curl -s https://raw.githubusercontent.com/Interconnects-AI/tracked-models/main/local-models.csv

# Fetch uncensored derivatives (also separate)
curl -s https://raw.githubusercontent.com/Interconnects-AI/tracked-models/main/uncensored-models.csv

# Get just the model IDs from primary list
curl -s https://raw.githubusercontent.com/Interconnects-AI/tracked-models/main/models.csv | tail -n +2 | cut -d',' -f3
```

## Scope

Post-ChatGPT LLMs and VLMs (released after Nov 30, 2022) with first-party weights on HuggingFace. Threshold: >100K total downloads for new additions (exceptions for notable recent releases).

### Core or local

`models.csv` is the core list and `local-models.csv` holds conversions of it. A
repository goes in one or the other by who published it and in what form:

| Repository | List |
|------------|------|
| The model maker's own checkpoint at its original precision, BF16 included | `models.csv` |
| The model maker's own FP8 or FP4 release (FP8, NVFP4, MXFP4) | `models.csv` |
| The model maker's own GGUF, MLX, ONNX, LiteRT, ExecuTorch, AWQ, GPTQ, W4A16 or int4/int8 conversion | `local-models.csv` |
| Anyone else's conversion of a tracked checkpoint, in any format, FP8 and FP4 included | `local-models.csv` |

In short: first-party FP8 and FP4 are core, and everyone else's are local.
NVIDIA's NVFP4 build of another lab's model is local and its downloads are
credited to that lab; NVIDIA's NVFP4 build of its own Nemotron is core.

### Original orgs

The project began with private daily download data from HuggingFace covering 7 organizations (1,971 models through July 10, 2025):

`deepseek-ai`, `google`, `meta-llama`, `microsoft`, `mistral-community`, `mistralai`, `Qwen`

The tracked list has since expanded to cover additional frontier model providers, VLM families, and historically significant LLM orgs.

## Excluded Models

Models intentionally excluded from tracking despite high download counts:

- **Guard/shield models** (Llama-Guard, ShieldGemma, Qwen3Guard, granite-guardian, wildguard, gpt-oss-safeguard, etc.) -- safety classifiers, not generative LLMs.
- **Models that are not LLMs or VLMs** -- embedding and reranking models, reward models and classifiers, speech recognition and synthesis models, audio tokenizers, image, video and 3D generators, vision backbones, masked-language encoders and robotics policies, even when they share a family name with a tracked LLM.
- **Auxiliary repositories** -- tokenizers, training-checkpoint dumps and configuration repositories.
- **Format and integer conversions** (GGUF, MLX, ONNX, LiteRT, AWQ, GPTQ, W4A16, int4/int8, 4-bit/8-bit), including first-party ones -- they are tracked in `local-models.csv` when its rules admit them. A model maker's own FP8, FP4 and BF16 releases stay in `models.csv`; see [Core or local](#core-or-local).
- **Models released before ChatGPT** (Nov 30, 2022).
- **Decision models** (any checkpoint with a `Decision` name segment, e.g. NVIDIA Nemotron-3.5-Decision, InternLM Intern-Decision and Sage-Decision, Tencent WeMM-Decision) -- specialized decision/routing fine-tunes that can draw very large download counts out of proportion to general LLM use. They are excluded from `models.csv` and `extra_models.csv` (policy: global reject pattern `(?:^|[-_])Decision(?:$|[-_])`); the previously tracked Intern-Decision checkpoints were removed on 2026-12-21.

## Changelog

### 2026-12-28
- Weekly Hugging Face sync
- Added 5 models to `models.csv` with parameter metadata: Ling-3.3-flash, Hy4.1-flash and three GLM-5.4 releases. Tencent Hy releases with dotted versions now match the primary family rule.
- Added 12 models to `extra_models.csv`: Agent-Venus, FineRich, LingSante, Sage-NCP Base and Instruct, LLM-jp 4.2 Thinking and FP8, and NVIDIA Dory2.0.

### 2026-12-22
- Added Mistral 5 Nano and Flash previews (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, `mistralai/NemoChonk-Flash-422B-A24B-Preview`) to `models.csv`. The sync had rejected them because Mistral's native format ships `params.json` instead of `config.json`; it now accepts either
- Added Ornith (`ornith-ai`, by DeepReinforce) to `models.csv` as a core organization: 16 first-party Ornith-1.0 and 1.5 checkpoints, including FP8 and NVFP4 releases, with 30 local conversions in `local-models.csv`. Ornith builds on Qwen3.5 with further training; it is core by manual review. DFlash draft models stay excluded
- Broader local-model coverage: new formats Basalt, NInfer and Strata; MTP, QAT and hardware-specific builds; cards listing several builds of one checkpoint (restores `antirez/deepseek-v4.1-flash-gguf`, dropped in the previous update; credited to `-1214`, which its card names for the current Q2 and MXFP4 downloads); and conversions by known converters that the Hub mislabels as fine-tunes or that declare no parent
- Logged local rows are now final: the weekly run only adds repositories and no longer reclassifies or drops existing ones when their cards change
- The weekly local-model PR lists downloads for added and removed repositories
- Added `uncensored-models.csv`: 577 uncensored or abliterated derivatives of 115 `models.csv` checkpoints with over 100K downloads each, plus its generator, validator and reviewed overrides. It is a separate list, outside the main and local totals, and updates with the weekly local-model PR

### 2026-12-21
- Weekly Hugging Face sync, with manual review
- Added 3 models to `models.csv`: allenai (`Olmo-Research-Preview-72B-A4B-Base`), meta-models (`Muse-Glimmer-1.5-30B`, `Muse-Glimmer-1.5-30B-NVFP4`)
- Added 9 models to `extra_models.csv`: allenai, apple, ibm-granite (`granite-switch-4.2-preview`), InfiX-ai, nex-agi (`Nex-IC`, `Nex-IC-Flash`, chip-design fine-tunes), nvidia (`Nemotron-Labs-Cascade-3-30B-A3B`)
- New exclusion: Decision models. Removed `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` (sync candidate) and `internlm/Intern-Decision-0.8B`, `-2B`, `-4B` from `models.csv`
- Reviewed includes in `metadata/local_models_overrides.json` now bypass the 100K lifetime-download floor, which only gates automatic discovery of third-party conversions. This also admits the previously held-back include `mlx-community/Qwen2.5-VL-7B-Instruct-4bit` (~87K downloads)
- New local format: ExecuTorch (`.pte` on-device exports). They stay out of `models.csv`/`extra_models.csv` and go to `local-models.csv`; added `meta-models/Muse-Glimmer-1.5-30B-ExecuTorch` and `meta-models/Muse-Glimmer-30B-ExecuTorch-PTE` (a scan of ~1,100 Hugging Face ExecuTorch repos found no other qualifying conversions)
- `nvidia/Amazon-FMR-Ergo-NVFP4` is a third-party conversion of `Amazon-FMR/Ergo-bf16`, so it belongs in `local-models.csv`, not `extra_models.csv`; added there as a reviewed include
- Policy: Muse-Glimmer primary pattern now covers versioned releases and Meta's own BF16/FP8/NVFP4 builds; new patterns for Olmo-Research-Preview, granite-switch-4.2-preview (extra) and Nex-IC (extra); NVIDIA's Amazon-FMR builds are rejected as third-party conversions
- 265 candidates rejected, 33 left for manual review

### 2026-12-15
- Added 1 model to `models.csv`: stepfun-ai (`stepfun-ai/Step-5-Preview-BF16`), with reviewed parameter and release-date metadata
- Improved `sync_hf_models.py` to auto-add first-party BF16/FP16 and official precision siblings of tracked checkpoints (bypassing `--since-days` for BF16/FP16 siblings)
- Improved `metadata/local_models.py` to canonicalize local conversion parents to their non-quantized (`-BF16` / unsuffixed) sibling in `models.csv` and enforce this in `--validate`
- Updated `local-models.csv` and `metadata/local_models_overrides.json`: remapped 20 conversions to non-quantized / exact upstream parents and excluded 7 distilled, pruned, sidecar, or multi-checkpoint mirror repos

### 2026-12-14
- Weekly Hugging Face sync
- Added 6 models to `models.csv`: deepseek-ai, inclusionAI, Nanbeige, thinkingmachines, Zyphra
- Added 23 models to `extra_models.csv`: baidu, inclusionAI, internlm, microsoft, nex-agi, tencent, thinkingmachines
- Added `deepseek-ai/DeepSeek-V4.1-Flash-1214` and `Zyphra/ZAYA1.5-8B-Diffusion` to `models.csv`, rejected `SoloSpec` speculative-decoding draft adapters globally (dropping `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec`) and NVIDIA third-party `MiMo` NVFP4 conversions, added `extra_models.csv` family rules for `Unlimited-SVG`, `SingVL`, `ZwZ2`, `Sage-{Evolve,Interaction,Med}`, `Sico-GUI`, `WeMM-Ecom`, and `TML-*-research`, and added reviewed parameter and release-date metadata for the 6 new `models.csv` rows
- Sorted the manual review section in `sync_hf_models.py` newest-first with a `created` column
- 252 candidates rejected, 19 left for manual review

### 2026-12-07
- Weekly Hugging Face sync
- Added 7 models to `models.csv`: h2oai, nvidia, openbmb
- Added 19 models to `extra_models.csv`: allenai, google, ibm-granite, ibm-research, llm-jp
- Rejected `DSpark` speculative-decoding draft models globally in `policy/model_policy.yml` (dropping `openbmb/MiniCPM5-15B-A2.5B-DSpark`) and added `extra_models.csv` family rules for `DR-Tulu`, `molmoweb2`, `medgemma`, `granite-docling`, and `granite-chem`
- Added reviewed parameter metadata for the 7 new `models.csv` rows
- 238 candidates rejected, 40 left for manual review

### 2026-12-04
- Added Amazon Ergo to `models.csv`: the three first-party checkpoints in the new `Amazon-FMR` namespace (`Ergo`, which is the MXFP4 release, `Ergo-bf16` and `Ergo-mxfp8`)
- Added the `Amazon-FMR` region (US), reviewed parameter metadata (1.1T total, 55B active) and release-date corrections (public release 2026-12-01) for those checkpoints
- Added an `Amazon-FMR` rule to `policy/model_policy.yml` so later Ergo checkpoints are added by the weekly sync; the `Ergo-dspark` draft model is excluded
- Added 32 more models to `models.csv` that the sync could not add: Qwen4 (`Qwen`), Ling 3.2 (`inclusionAI`), Molmo3 and olmicro (`allenai`), and four namespaces new to tracking: `RecursiveSI` (Flint), `ricursiveAI` (Ripple), `XingChen-AGI` (Xing and TeleOCR) and `Nanbeige`
- Added 27 models to `extra_models.csv`: facebook (MobileLLM-R2), XingChen-AGI (the Xing 4.0 Intent fine-tune), and the new namespaces IFM, InfiX-ai, nex-agi and yandex
- Added regions for the 8 new namespaces and reviewed parameter metadata for the new `models.csv` rows
- Policy: the Qwen rule now matches Qwen4 and later generations, the Ling rule matches every 3.x release, and each new namespace has a family rule so the weekly sync adds its later checkpoints
- Added 151 release-date corrections: 86 verified for the checkpoint itself (launch posts, model-card release fields, first public activity) and 65 for variants that went public in the same launch as a verified or already-recorded sibling. 105 are checkpoints from August 2026 onward; 46 are older variants
- Removed two corrections that outside activity on the repository contradicts: `Qwen/Qwen3-235B-A22B-Instruct-2507` and `deepseek-ai/DeepSeek-V3-0324` were both public on their Hugging Face creation date

### 2026-11-30
- Weekly Hugging Face sync
- Added 3 models to `models.csv`: baidu
- Added 1 models to `extra_models.csv`: inclusionAI
- 211 candidates rejected, 27 left for manual review
- Added reviewed parameter metadata for the 3 ERNIE 5.5 Flash Preview checkpoints the sync added

### 2026-11-23
- Weekly Hugging Face sync
- Added 8 models to `models.csv`: microsoft, tencent, thinkingmachines
- Added 17 models to `extra_models.csv`: ATH-MaaS, inclusionAI, microsoft, nvidia, tencent
- Promoted 16 core LiquidAI `LFM2` and `LFM2.5` checkpoints from `extra_models.csv` to `models.csv` with reviewed parameter metadata, and added a LiquidAI core-model inclusion rule in `policy/model_policy.yml`
- Added reviewed parameter metadata for the new `models.csv` rows
- Documented that healthcare and other domain-specific fine-tunes belong in `extra_models.csv`
- 258 candidates rejected, 12 left for manual review

### 2026-11-16
- Weekly Hugging Face sync
- Added 17 models to `models.csv`: baidu, ByteDance-Seed, h2oai, inclusionAI, LiquidAI, mistralai, nvidia, thinkingmachines, typhoon-ai
- Added 3 Duo models from inclusionAI to `extra_models.csv` and the H2O Lightning 4B GGUF to `local-models.csv`
- 245 candidates rejected, 16 left for manual review

### 2026-11-11
- Added 69 models the sync had missed to `models.csv`: ai21labs, allenai, dots-studio, google, ibm-granite, internlm, LiquidAI, meituan-longcat, meta-models, microsoft, mistralai, moonshotai, nvidia, openbmb, OpenGVLab, Qwen, reflection, stepfun-ai, thinkingmachines, tiiuae, upstage, XiaomiMiMo, zai-org, Zyphra
- Added 37 models to `extra_models.csv`: apple, bigcode, CohereLabs, GSAI-ML, LGAI-EXAONE, LiquidAI, llm-jp, nvidia, Salesforce, state-spaces, typhoon-ai
- Added the current ids of 22 renamed repositories beside their old rows: `AIDC-AI` is now `ATH-MaaS`, `AI-MO` is now `project-numina`, the `rednote-hilab` dots models moved to `dots-studio`, plus `mistral-experimental/pixtral-12b`
- Added reviewed parameter metadata for 68 of the new `models.csv` rows and copied it for the 4 renamed ones
- The weekly sync now looks at repositories created in the last 45 days instead of 14, opens a pull request whenever a candidate needs review, follows renamed repositories, and no longer rejects a checkpoint for bundling ONNX or OpenVINO files beside its own weights
- `metadata/model_parameters.csv` is now the only file to edit for parameter counts. The generated copy in `model_sizes.py` is deleted, and `generate_model_sizes.py` became `validate_model_parameters.py`, which only validates the CSV.

### 2026-11-10
- Added 8 manually approved models to `models.csv`: ibm-granite, meta-models, reflection
- Added reviewed parameter metadata for those 8 plus `stepfun-ai/Step-5-Preview` (metadata only)
- Added release-date corrections for Granite 4.2 and Muse Spark Open, whose Hugging Face repositories predate their public launches
- Removed 78 rows from `models.csv` that are not LLMs or VLMs (reward models and classifiers, embeddings and rerankers, speech models, image and video generators, vision backbones, tokenizers and checkpoint dumps, pre-ChatGPT models), plus 15 legacy `THUDM` rows that only aliased removed or moved rows
- Moved 54 first-party format and integer conversions (GGUF, MLX, ONNX, LiteRT, AWQ, GPTQ, W4A16, int4/int8, 4-bit/8-bit) from `models.csv` to `local-models.csv`, which now recognises LiteRT bundles; removed 10 more that the local-model rules cannot place
- Moved the four Gemma 4 `-qat-w4a16-ct` rows to `local-models.csv` as well, now that their parent QAT checkpoints are tracked
- The sync policy now rejects those tasks and LiteRT, W4A16, int4/int8 and n-bit names so they are not added again
- Wrote down the core-or-local rule: first-party FP8 and FP4 releases are core, everyone else's are local. The policy now rejects NVIDIA's FP8 and FP4 builds of other labs' models, which `local-models.csv` already tracks

### 2026-11-04
- Added 17 manually approved models to `models.csv`: baidu, h2oai, inclusionAI, LiquidAI, openbmb
- Added reviewed parameter metadata for all 17 checkpoints and discovery coverage for LiquidAI LFM3

### 2026-11-02
- Weekly Hugging Face sync
- Added 1 models to `models.csv`: inclusionAI
- 78 candidates rejected, 23 left for manual review

### 2026-10-27
- Added 17 manually approved models to `models.csv`: deepseek-ai, h2oai, inclusionAI, LiquidAI, microsoft, MiniMaxAI, openbmb, rednote-hilab, tencent

### 2026-10-26
- Weekly Hugging Face sync
- Added 4 models to `models.csv`: inclusionAI, LiquidAI (the rest of this window's matches landed in the 2026-10-19 sync)
- 86 candidates rejected, 11 left for manual review

### 2026-10-19
- Weekly Hugging Face sync
- Added 12 models to `models.csv`: ibm-granite, LiquidAI, nvidia
- Added 3 models to `extra_models.csv`: nvidia
- 93 candidates rejected, 21 left for manual review

### 2026-10-13
- Added `local-models.csv`: 1,606 conversion-only local copies of `models.csv` checkpoints, with parent region attribution, plus its generator, validator and reviewed overrides.

### 2026-09-28
- Weekly Hugging Face sync
- Added 9 models to `models.csv`: internlm, LiquidAI, XiaomiMiMo
- Added 4 models to `extra_models.csv`: apple, llm-jp
- Added discovery rules for Intern-Decision, LLM-jp 4.1, and LensVLM; expanded MiMo V2 matching to include minor versions and variants
- 21 candidates rejected, 4 left for manual review

### 2026-09-14
- Weekly Hugging Face sync
- Added 18 models to `models.csv`: CohereLabs, deepseek-ai, inclusionAI, internlm, nvidia, openbmb
- 31 candidates rejected, 9 left for manual review

### 2026-09-07
- Weekly Hugging Face sync
- Added 8 models to `models.csv`: deepseek-ai, inclusionAI, Qwen, tencent
- 33 candidates rejected, 4 left for manual review

### 2026-09-03
- Classified EleutherAI and BigCode as US using institutional attribution, while retaining their international research context
- Documented TII's UAE attribution without changing its region bucket

### 2026-08-31
- Weekly Hugging Face sync
- Added 8 models to `models.csv`: Qwen, tencent, zai-org
- 25 candidates rejected, 8 left for manual review

### 2026-08-25
- Added `arxiv_models.csv` as a separate family-level research-paper tracking list
- Documented 42 curated historical families and five future-only families, including Apertus and Marin
- Grouped Tulu and Molmo under OLMo, removed low-priority historical families from the curated view, and clarified Llama and Hunyuan aliases
- Added three official Marin checkpoints and eight additional Apertus checkpoints to `extra_models.csv`
- Classified `marin-community` as a US organization in the canonical region registry

### 2026-08-24
- Weekly Hugging Face sync
- Added 9 models to `models.csv`: inclusionAI, LiquidAI
- 28 candidates rejected, 7 left for manual review

### 2026-08-20
- Added Moondream 3.1 and LongCat 2.0 to the primary list with family discovery rules
- Added reviewed parameter metadata for 12 Artifacts Log issue 23 checkpoints plus two release-date corrections; the other 10 remain unranked RAM-only metadata
- Added 5 current Artifacts Log checkpoints to `models.csv`: CohereLabs, dots-studio, meta-models, Motif-Technologies, nvidia
- Promoted North Micro Vision from `extra_models.csv` and added reviewed parameter metadata for all 5 checkpoints plus Ling 3.0 tiny
- Added four official release-date corrections and discovery coverage for the new primary families

### 2026-08-19
- Added 5 headline checkpoints to `models.csv`: CohereLabs, moonshotai, thinkingmachines, Zyphra
- Promoted Command A+ from `extra_models.csv` and added reviewed Kimi K3, Inkling, Inkling-Small, and ZAYA1 parameter metadata

### 2026-08-17
- Weekly Hugging Face sync
- Added 14 models to `models.csv`: deepseek-ai, inclusionAI, internlm, LiquidAI, nvidia, Qwen
- Added 6 models to `extra_models.csv`: CohereLabs, nvidia
- 21 candidates rejected, 1 left for manual review

### 2026-08-10
- Weekly Hugging Face sync
- Added 21 models to `models.csv`: inclusionAI, internlm, LiquidAI, poolside
- Added 2 models to `extra_models.csv`: LGAI-EXAONE
- 24 candidates rejected, 0 left for manual review

### 2026-08-03
- Weekly Hugging Face sync
- Added 3 models to `models.csv`: deepseek-ai, LiquidAI
- Added 3 models to `extra_models.csv`: LGAI-EXAONE, swiss-ai
- 15 candidates rejected, 4 left for manual review

### 2026-07-20
- Weekly Hugging Face sync
- Added 2 models to `models.csv`: internlm
- 32 candidates rejected, 6 left for manual review

### 2026-07-13
- Weekly Hugging Face sync
- Added 2 models to `extra_models.csv`: nvidia
- 33 candidates rejected, 11 left for manual review

### 2026-07-06
- Weekly Hugging Face sync
- Added 6 models to `models.csv`: deepseek-ai, LiquidAI, Qwen, tencent
- 37 candidates rejected, 9 left for manual review

### 2026-06-15
- Weekly Hugging Face sync
- Added 5 models to `models.csv`: google, MiniMaxAI, moonshotai, XiaomiMiMo
- Added 2 models to `extra_models.csv`: CohereLabs
- 26 candidates rejected, 5 left for manual review

### 2026-06-08
- Weekly Hugging Face sync
- Added 18 models to `models.csv`: google, nvidia
- Added 3 models to `extra_models.csv`: LiquidAI
- 47 candidates rejected, 1 left for manual review

### 2026-06-01
- Weekly Hugging Face sync
- Added 2 models to `extra_models.csv`: LiquidAI
- 33 candidates rejected, 3 left for manual review

### 2026-05-25
- Weekly Hugging Face sync
- Added 10 models to `models.csv`: openbmb
- Added 5 models to `extra_models.csv`: AIDC-AI, CohereLabs, opendatalab
- 42 candidates rejected, 0 left for manual review

### 2026-05-17
- Weekly Hugging Face sync
- Added 67 models to `models.csv` across 18 orgs: allenai, arcee-ai, ByteDance-Seed, deepseek-ai, google, HuggingFaceTB, ibm-granite, inclusionAI, internlm, MiniMaxAI, mistralai, moonshotai, nvidia, openbmb, Qwen, tencent, XiaomiMiMo, zai-org
- Added 18 models to `extra_models.csv` across 7 orgs: AIDC-AI, apple, LGAI-EXAONE, LiquidAI, llm-jp, nvidia, opendatalab
- 262 candidates rejected, 0 left for manual review

### 2026-03-26
- Synced new HuggingFace models since the last CSV update with `sync_hf_models.py`
- Added new models to `models.csv` across 15 existing orgs: allenai, arcee-ai, baidu, ibm-granite, inclusionAI, internlm, microsoft, MiniMaxAI, mistralai, nvidia, openbmb, Qwen, rednote-hilab, tencent, zai-org
- Added new models to `extra_models.csv` across 8 orgs: AIDC-AI, CohereLabs, GSAI-ML, LGAI-EXAONE, LiquidAI, llm-jp, opendatalab, OpenHands

### 2026-02-08
- Added `extra_models.csv` with 119 models across 25 orgs (20 new, 5 existing)
- Secondary tracking list for broader ecosystem coverage, can be promoted to `models.csv`

### 2026-02-07
- Added 169 models across 9 new orgs and 11 existing orgs
- Removed 11 guard/shield models (granite-guardian, Qwen3Guard, vaultgemma)
- New orgs: OpenGVLab, tiiuae, baichuan-inc, llava-hf, EleutherAI, facebook, moondream, vikhyatk, rednote-hilab
- Filled gaps in google, microsoft, nvidia, meta-llama, ByteDance-Seed, and other existing orgs
- Scope: post-ChatGPT models only (released after Nov 30, 2022) with >100K total downloads

### 2026-01-09
- Added arcee-ai Trinity collection (8 models): Trinity-Mini, Trinity-Mini-Base, Trinity-Mini-Base-Pre-Anneal, Trinity-Mini-GGUF, Trinity-Nano-Base, Trinity-Nano-Base-Pre-Anneal, Trinity-Nano-Preview, Trinity-Nano-Preview-GGUF
- Added arcee-ai AFM 4.5B series (5 models): AFM-4.5B, AFM-4.5B-Base, AFM-4.5B-GGUF, AFM-4.5B-ov, AFM-4.5B-Preview

## License

Apache 2.0
