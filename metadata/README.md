# Curated Metadata

Neutral metadata for tracked Hugging Face models that is useful across
Interconnects analysis projects.

## Files

### `organization_regions.csv`

Canonical ATOM geography buckets for releasing organizations, keyed by exact
Hugging Face namespace.

| Column | Description |
|--------|-------------|
| `hf_org` | Exact, case-sensitive Hugging Face namespace (the first segment of an `org/checkpoint` ID). |
| `region` | One of `us`, `china`, `eu`, `other`, or `unknown`. |
| `notes` | Concise classification context. Required when `region` is `unknown`. |

Classify the primary base of the organization publishing or developing the
release. Do not inherit geography from a base model, a collaborator, an
individual uploader, or the location of Hugging Face infrastructure. The `eu`
value is ATOM's Europe-facing product bucket, not a claim of European Union
legal membership. `other` means a reviewed primary base outside the three named
buckets; it is never a fallback for missing evidence. Use `unknown` when a
distributed collaboration, reupload community, or other ambiguous namespace has
no defensible single primary base. An absent namespace remains unreviewed.

Institutional attribution does not imply that every contributor or research
activity is in that region. A jointly governed project may use the shared
region of its formally responsible lead institutions when that attribution is
explicit in `notes`; incidental collaborators alone do not establish it.
For example, BigCode is attributed to the US through its joint leads Hugging
Face and ServiceNow, while retaining its international collaboration context.

Keep legacy and renamed namespaces as separate exact rows so downstream tools
can join without their own alias tables. Registry rows are sorted
case-insensitively by `hf_org`. Every organization in `models.csv` and
`extra_models.csv` must have a row, while additional organizations used by
Artifacts Hub and other consumers are allowed.

Supporting first-party evidence belongs in the correction issue or pull request
rather than as a per-row source URL. Validate the registry and its tracked-list
coverage with:

```bash
python metadata/validate_organization_regions.py
python -m unittest metadata/test_validate_organization_regions.py
```

### `model_parameters.csv`

Canonical, referenceable total and active parameter counts plus MoE
classification for exact Hugging Face checkpoints.

| Column | Description |
|--------|-------------|
| `model_id` | Exact, case-sensitive Hugging Face `org/checkpoint` ID. |
| `total_params_b` | Official architectural/reported total in decimal billions. |
| `active_params_b` | Explicit per-token active count in decimal billions, when known. |
| `is_moe` | `true` or `false` when known; otherwise blank. |
| `notes` | Rounding, approximation, corrections, or legacy-data context. |

Total parameters are not checkpoint file size or a raw safetensors tensor sum.
Active parameters are never inferred from total parameters, including for dense
models. Store one explicit row per checkpoint; do not inherit values across a
family or normalize model ID casing.

Prefer full architectural totals. If the publisher's reported model size covers
a backbone and excludes auxiliary vision, memory, or prediction modules, state
that scope in `notes`. A component count near a size cutoff does not establish
which side the full model falls on; keep unresolved cases visible for review.

`is_moe` records architecture only; it does not fill a missing active count.
Rows migrated from the older manual-size table remain usable and carry a
`Legacy data; not recently reviewed.` note. Approximate values are described in
notes. Include supporting evidence in the correction issue or pull request so
it remains in GitHub history without being duplicated in the CSV.

The CSV is the only place parameter counts are stored. After editing it, run
the validator:

```bash
python metadata/validate_model_parameters.py
```

It checks exact headers, unique IDs, positive decimal values, tri-state
`is_moe`, stripped notes, and `active_params_b <= total_params_b`. CI runs the
same check.

Audit size coverage against the primary `models.csv` list with:

```bash
python -m metadata.audit_parameter_coverage --json-output /tmp/parameter-coverage.json
python -m metadata.audit_parameter_coverage --base-ref origin/main --check
```

The report separates known totals strictly above 100B, known smaller models,
and missing sizes. Secondary models in `extra_models.csv` do not affect these
counts. A missing total means unclassified, never zero or below 100B.
Exactly 100B entries are listed separately for review of rounding and component
scope before using a strict >100B cutoff.

CI rejects newly tracked checkpoints without size metadata and removal of
previously known sizes. Existing gaps remain listed in the downloadable CI
report; `--check` without a baseline requires complete coverage. Weekly model
sync PRs also list new gaps for source review. Review the official card, paper,
or launch document before adding each exact checkpoint's total. Tokenizers,
draft heads, and ambiguous component totals must not inherit the size of the
model named in their repository ID.

### `release_date_corrections.csv`

Manual release-date corrections for models where Hugging Face `created_at`
does not match the public release date.

| Column | Description |
|--------|-------------|
| `model_id` | Full Hugging Face model identifier. |
| `hf_created_at` | Hugging Face repository creation date. |
| `actual_release_date` | Curated public release date to use for release-relative analysis. |
| `notes` | Reason or source context for the correction. |

After editing the registry, validate its exact headers, checkpoint IDs, dates,
unique rows, and notes:

```bash
python metadata/validate_release_date_corrections.py
python -m unittest metadata/test_validate_release_date_corrections.py
```

### `provider_x_handles.csv`

Canonical mapping from Hugging Face `provider` namespaces to public company
display names and X handles, used for Artifacts Log social posts and cross-repo
reporting (migrated from `open-model-analysis/data/provider_x_handles.csv`).

| Column | Description |
|--------|-------------|
| `provider` | Exact Hugging Face org/user/family key. |
| `company_name` | Public display name used in social posts. |
| `x_handle` | Official X handle (`@handle`), or blank when none exists / suspended. |
| `status` | Verification status (`manual-override`, `hf-org-linked`, `company-handle-via-web`, `accepted-parent-org-handle`, `org-handle`, `no-dedicated-x`, etc.). |
| `source` | Supporting Hugging Face org page, model card, company site, or X profile URL. |

Keep rows sorted case-insensitively by `provider`, preserve `#` header notes
and `manual-override` rows, and use Unix (`\n`) line endings.

## Conventions

- Dates use `YYYY-MM-DD`.
- Parameter counts are stored as billions to match common model naming and
  analysis conventions.
- Total and active parameters remain separate for MoE models.
- Metadata here is intentionally public and project-neutral; analysis-specific
  code should consume these files rather than duplicating local corrections.

## Source Reliability

Hugging Face API metadata is useful for discovery and fallback only. Repository
`created_at` can precede a public launch because weights are often uploaded
privately first. Raw safetensors parameter counts can include auxiliary modules
such as vision towers, projectors, or multi-token-prediction heads. Model names
can advertise rounded values, active parameters, or a family size instead of an
exact architectural total. Promote metadata only after manual review of an
official model card, paper, or launch document. Include that evidence in the
correction issue or pull request; do not persist its URL in the metadata CSV.

To report an incorrect release date or parameter count, open a
[tracked-models issue](https://github.com/Interconnects-AI/tracked-models/issues/new)
and include the checkpoint, proposed value, supporting link, and explanation.

## Hub Refresh

Artifacts Hub pulls `model_parameters.csv` and `release_date_corrections.csv`
plus `organization_regions.csv` during its daily scheduled sync. Metadata
changes can therefore take up to a day to appear; no cross-repository dispatch
token is required.

## Downstream Contract

Downstream projects depend on this directory's file names, field names, and
basic data shapes. Do not change the format of `organization_regions.csv`,
`model_parameters.csv`, or `release_date_corrections.csv`
without coordinating matching updates in those consumers.
