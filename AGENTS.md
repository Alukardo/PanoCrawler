# PanoCrawler Agent Guide

Updated: 2026-08-21

This is the authoritative guide for AI coding agents and external automation
working on PanoCrawler. It combines the architecture handoff, numbered Pipeline
contract, production-data boundaries, and reusable orientation API.

## Project Purpose And Boundary

PanoCrawler's core responsibility is:

```text
coordinate or pano ID
-> official Google Street View metadata
-> tile download and stitching
-> panorama processing
-> atomic PNG persistence
-> atomic info.csv upsert
```

Sequence discovery, training pairs, audit, revalidation, quality datasets, and
visualization are higher-level workflows or tools. Do not move their business
semantics into the download core.

Production config currently uses `panorama_orientation_mode: "none"`. Do not
assume saved images have been heading-shifted unless the target dataset says so.

## Safe Operating Rules

- Use `.venv/bin/python` from the project root for every Python command.
- Avoid heredocs such as `python <<'PY'`; use existing scripts or normal files.
- Treat `images_root`, `images_dir`, `metadata_path`, and `runtime/` as real data.
- Do not run `download`, `sequence`, or `quality` without explicit authorization.
- Resolve actual output paths before any command that can write data.
- Run `.venv/bin/python -m pytest -q` before committing code changes.
- Preserve unrelated dirty-worktree changes. Never reset or restore them.
- `panorama/api.py` and `panorama/meta_cache.py` are intentionally deleted in
  the current worktree; do not restore them without a specific reason.
- Use the operator's proxy environment for Git commands when required.
Do not write proxy settings into global or local Git config.

## Start Checklist

1. Run the proxied `git status --short --branch` and inspect the dirty worktree.
2. Read `README.md`, this guide, and tests relevant to the requested change.
3. Locate the numbered Pipeline stage before changing workflow behavior.
4. Inspect `tests/test_pipelines.py` and related panorama/sequence tests.
5. Resolve and report paths before running commands that may write data.
6. After implementation, run tests, `git diff --check`, and dependency checks.

## Architecture

```text
python -m panocrawler
        |
        v
panocrawler/cli.py
        |
        +--> DownloadPipeline (DL-01..DL-11)
        |
        +--> SequencePipeline (SQ-01..SQ-14)
        |          |
        |          +--> DownloadPipeline per member
        |
        +--> TP / AU / RV / QD offline pipelines
        |
        +--> read-only visualization server

Pipeline layer -> core services -> panorama implementation modules
Tools layer    -> pipeline/core artifacts
```

| Path | Responsibility |
|---|---|
| `panocrawler/core/` | Download result models and atomic metadata/image storage |
| `panocrawler/pipeline/base.py` | `StageDefinition`, sequential executor, timing, and failure reports |
| `panocrawler/pipeline/download.py` | `download/v1`, DL-01 through DL-11 |
| `panocrawler/pipeline/sequence.py` | `sequence/v1`, SQ-01 through SQ-14 and crawl runner |
| `panocrawler/tools/` | TP/AU/RV/QD pipelines and read-only visualization |
| `panorama/` | Canonical domain implementations and stable public API |
| `web/visualization/` | Local browser visualization assets |

Dependency rules:

- `core` must not import `pipeline` or `tools`.
- `SequencePipeline` must not download tiles, encode PNGs, or modify `info.csv`
  directly.
- SQ-11 must call the complete `DownloadPipeline` for every member.
- Offline tools must not change download or sequence lifecycle state.
- The CLI is the composition root and may depend on core, pipeline, and tools.
- New workflow logic belongs in the relevant numbered Pipeline under `panocrawler/`.

## Pipeline Contract

Stage IDs are stable documentation and log identifiers. They are not persisted
in dataset CSV files and must not be used as data primary keys. A behaviorally
incompatible reorder requires a new Pipeline version.

Each Stage needs a clear input, primary result or side effect, and failure
condition. Do not turn pure mathematical helpers into Stages. Tile download and
stitching stay together so tiles can be pasted directly into the canvas.

When changing stage order or semantics:

1. Update the static stage definitions.
2. Update exact-order tests and this document.
3. Upgrade `download/v1` or `sequence/v1` for incompatible behavior.

Do not dynamically register Stages from YAML or introduce Airflow, Prefect, or
another workflow engine.

## DownloadPipeline (`download/v1`)

```text
DL-01 validate_request
  -> DL-02 resolve_panorama
  -> DL-03 fetch_metadata
  -> DL-04 check_existing_output
  -> DL-05 plan_tile_grid
  -> DL-06 download_and_stitch_tiles
  -> DL-07 normalize_image
  -> DL-08 apply_orientation
  -> DL-09 validate_image
  -> DL-10 persist_image
  -> DL-11 persist_metadata
```

| Stage | Input | Output or side effect | Failure behavior |
|---|---|---|---|
| DL-01 | coordinate, pano ID, or `Panorama` | validated request | no files written |
| DL-02 | request | resolved pano ID | stops when no pano exists |
| DL-03 | pano ID | official metadata and CSV record | official cache may update |
| DL-04 | output paths | download, skip, or repair decision | read-only |
| DL-05 | metadata | zoom, canvas, and tile grid | read-only |
| DL-06 | tile plan | stitched in-memory canvas | no dataset files written |
| DL-07 | canvas | cropped and resized image | in-memory only |
| DL-08 | normalized image | oriented final image | in-memory only |
| DL-09 | final image | validation result | rejects invalid output |
| DL-10 | final image | atomically committed PNG | cleans temporary PNG on failure |
| DL-11 | core and extension fields | atomic `info.csv` upsert and result | rerun repairs metadata |

Recovery rules:

- PNG and metadata exist: `already_exists`.
- PNG exists and metadata is missing: skip network and return
  `metadata_repaired`.
- Metadata exists and PNG is missing: download and replace the PNG.
- Failure before DL-10: clean temporary files and do not write metadata.
- DL-10 succeeds and DL-11 fails: return `image_saved_metadata_failed`; the next
  run repairs metadata without downloading again.

`DownloadResult.status` values:

```text
created
already_exists
metadata_repaired
image_saved_metadata_failed
failed
quota_exceeded
```

## SequencePipeline (`sequence/v1`)

```text
SQ-01 validate_sequence_request
  -> SQ-02 select_search_point
  -> SQ-03 resolve_anchor
  -> SQ-04 collect_linked_metadata
  -> SQ-05 build_candidate_edges
  -> SQ-06 validate_edges
  -> SQ-07 prune_graph
  -> SQ-08 order_components
  -> SQ-09 split_and_classify_sequences
  -> SQ-10 persist_sequence_plan
  -> SQ-11 download_members [DownloadPipeline per member]
  -> SQ-12 audit_download_results
  -> SQ-13 recover_subsequences
  -> SQ-14 finalize_sequence
```

| Stage | Primary responsibility |
|---|---|
| SQ-01 | Validate length, distance, date, and heading settings |
| SQ-02 | Accept a coordinate or select one from configured regions |
| SQ-03 | Resolve the anchor with official `panoIds` |
| SQ-04 | Breadth-first expansion through official metadata links |
| SQ-05 | Build bidirectional candidate edges |
| SQ-06 | Validate date, 12m/15m distance rules, and reciprocal headings |
| SQ-07 | Apply degree limits and sharp-turn pruning |
| SQ-08 | Order connected components into linear chains |
| SQ-09 | Split and classify eligible versus review-only sequences |
| SQ-10 | Persist edge evidence and discovered/validated manifest state |
| SQ-11 | Invoke the complete DownloadPipeline for eligible members |
| SQ-12 | Audit planned members against PNG and metadata availability |
| SQ-13 | Recover subsequences and record parent-child relationships |
| SQ-14 | Finalize edges, membership, and lifecycle state |

SQ-01 through SQ-09 are discovery and graph computation. SQ-10 is the first
sequence persistence boundary. SQ-12 checks PNG and metadata. SQ-13 records
recovered sequences with `parent_sequence_id`; SQ-14 commits final state.

Verified edges require mutual links, equal non-empty dates, and direction
continuity. Edges at or below 12m use the normal gate. Edges above 12m through
15m require reciprocal official headings within the configured tolerance.
Continuity grouping alone does not grant download or training eligibility.
Two-panorama components stay review-only; eligible sequences have at least
three members.

`SequenceCrawlRunner` only repeats SequencePipeline while the target and search
limits are unmet and quota is available. It owns no graph or download logic.

## Offline Pipelines

- `SI-01..03`: rebuild the derived local catalog, filter eligible segments, read
  requested images by verified reference. Sources and reviews remain read-only.
- `SS-01..03`: verify package and review identity, exclude whole scenes on blur before segment screening,
  publish a separate selection via `run_acquisition.py --verify-package`.
- `TP-01..03`: screen whole sequences and prepare output, generate training pairs, report.
- `AU-01..03`: load metadata, analyze continuity, emit report.
- `RV-01..03`: load source, revalidate graph, write separate outputs.
- `QD-01..03`: collect candidates, build quality dataset, evaluate thresholds.

They consume crawler artifacts and do not change download or sequence lifecycle
state. Visualization is read-only and needs no Pipeline abstraction.

## Production Data And Persistence

`images_root` in `config/core.yaml` points to a real external dataset. Relative paths
resolve from that root:

```text
pano/                       processed PNG files
info.csv                    panorama metadata
sequence_edges.csv          verified edge evidence
sequence_manifest.csv       sequence lifecycle
```

Repository-local `runtime/` contains:

```text
official_streetview_metadata.json  official metadata cache
google_api_usage.json              quota accounting
search_coverage.json               deterministic grid progress and pending cells
sequence_search_coverage.json      independent Sequence grid progress
```

`runtime/` is not ordinary development cache. Never remove these files during
cache cleanup unless the user explicitly requests a metadata-cache or quota
reset. Repository `__pycache__`, `.pyc`, and `.pytest_cache` may be removed while
preserving `.venv/`.

The ordinary and Sequence workflows use the same grid algorithm but independent
state files, so an optional workflow cannot consume the core download coverage.
Each stores compact per-region cursors, outcome counters, and unresolved pending
cells. Pending cells are reserved atomically before network discovery and are
retried after interruption. Region IDs must be unique. Changing a region ID,
bounds, the region set, or `crawl_grid_spacing_meters` requires an intentional
state migration or an explicit reset of the affected coverage file alone. Never
delete the metadata cache or quota state as a side effect of a coverage reset.

Persistence order:

```text
temporary PNG -> atomic PNG replace -> atomic info.csv upsert
```

Current `info.csv` schema:

```text
pano_id,lat,lon,heading,pitch,roll,date,search_point,search_point_id,step_index
```

The core owns the first seven fields. Remaining fields are opaque extension
attributes. Higher-level workflows must not overwrite core fields, and
`MetadataRepository` must preserve unknown columns. Legacy rows without
`search_point_id` are backfilled as `unknown`.

Sequence manifest states:

```text
discovered, validated, downloading, ready, failed, review_only
```

Legacy `planned`, `partial`, `rejected`, and `insufficient_length` remain
readable. Recovered subsequences use `parent_sequence_id`.

Do not modify or migrate production images, CSV files, caches, or manifests as
part of architecture cleanup.

## Configuration Ownership

| File | Content |
|---|---|
| `config/core.yaml` | Download, paths, processing, API, cache, quota, common columns |
| `config/sequence.yaml` | Sequence length, distance, heading, date, turn, candidates |
| `config/training.yaml` | Pair selection, distance threshold, output naming |
| `config/regions.yaml` | Random search regions |

API keys belong only in `.apikey` or `GOOGLE_API_KEY`. Never put them in YAML,
logs, fixtures, or committed content.

## Orientation Modes And API

`panorama_orientation_mode` supports:

- `none`: copy with no orientation adjustment.
- `heading`: heading-only horizontal wrap shift.
- `full`: one-pass heading, pitch, and roll spherical reprojection; experimental.

Do not enable `full` blindly. Official Tiles `tilt` maps to public
`Panorama.pitch`; retain raw `tilt` in cache. Spherical interpolation can affect
sharpness, seams, poles, and the horizon, so compare real samples first.

Preferred public imports:

```python
from PIL import Image
from panorama import (
    PanoramaTransformer,
    apply_heading_adjustment,
    apply_metadata_orientation_adjustment,
    apply_orientation_adjustment,
    heading_shift_pixels,
    horizontal_wrap_shift,
    metadata_pitch_delta_degrees,
    metadata_roll_delta_degrees,
    orientation_rotation_matrix,
)
```

Direct `from panorama.panorama_transform import PanoramaTransformer` is valid.

Heading-only adjustment:

```python
img = Image.open("input.png")
adjusted = apply_heading_adjustment(img, heading=180.0)
adjusted.save("heading_adjusted.png")
```

`apply_heading_adjustment()` is pure and never reads `config/core.yaml`.

Configurable transforms:

```python
PanoramaTransformer("none").transform(img, heading=90, pitch=95, roll=359)
PanoramaTransformer("heading").transform(img, heading=90)
PanoramaTransformer("full").transform(img, heading=90, pitch=95, roll=359)
```

Use `PanoramaTransformer.from_config(config)` or
`get_panorama_transformer()` only when project config should control behavior.

Full reprojection:

```python
final = apply_metadata_orientation_adjustment(
    img,
    heading=90.0,
    pitch=95.0,
    roll=359.0,
    resample="bilinear",
)
```

Normalization rules:

- `pitch_delta = pitch - 90`
- `roll_delta = roll` wrapped into `[-180, 180]`
- `heading` is used directly in degrees

Use `nearest` for exact pure-heading equivalence tests and `bilinear` for
smoother full reprojection.

## Quality Metrics

`build_quality_metrics()` returns `orientation_mode`,
`orientation_mean_abs_diff`, and legacy `heading_mean_abs_diff`. New consumers
should prefer `orientation_mean_abs_diff`. The expected image currently uses the
same transformer, so the metric does not independently prove algorithmic
correctness.

## Unified CLI And Risk

```bash
.venv/bin/python -m panocrawler --help
.venv/bin/python -m panocrawler download --random
.venv/bin/python -m panocrawler download --location LAT LON
.venv/bin/python -m panocrawler download --pano-id PANO_ID
.venv/bin/python -m panocrawler sequence
.venv/bin/python -m panocrawler train-pairs
.venv/bin/python -m panocrawler audit --gap-threshold-meters 12
.venv/bin/python -m panocrawler revalidate --limit 2000 --max-live-requests 0
.venv/bin/python -m panocrawler quality
.venv/bin/python -m panocrawler visualize
```

| Command | Network/API | Writes production data | Default policy |
|---|---:|---:|---|
| `--help` | no | no | safe |
| `audit` | no | no | safe |
| `revalidate --max-live-requests 0` | no | separate artifact | resolve path first |
| `visualize` | no | no | read-only local service |
| `download` | yes | yes | explicit user request required |
| `sequence` | yes | yes | explicit user request required |
| `quality` | yes | quality dataset | confirm path and quota |
| `train-pairs` | no | rebuilds `temp/` | confirm overwrite |

Random `download` and non-explicit `sequence` use deterministic finite-grid
coverage rather than independent random points. Regions advance at comparable
coverage ratios, `panoIds` discovery batches at most 100 locations, and repeated
pano IDs in one batch are deduplicated. Summaries expose coverage ratio,
duplicate-hit ratio, pending cells, consecutive no-new cells, outcome counts,
and sequence candidate truncations. These metrics establish coverage of the
configured sampling grid, not a guarantee that every panorama in Google's
mutable private dataset was discovered. A smaller grid spacing increases both
density and API/search cost.

Tests and dependency checks:

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m pip check
```

Most recent full verification on 2026-08-21: `128 passed`. Tests recreate
`__pycache__` and `.pytest_cache`; after cleanup, do not rerun Python merely to
prove caches are empty.

## Common Modification Routes

- Single panorama: start at the matching DL stage. Network/tile details belong
  in core, workflow decisions in Stages, and writes in `MetadataRepository`.
- Sequence rules: change SQ-05 through SQ-09 and `config/sequence.yaml`; keep
  mutual-link, date, distance, heading, and turn evidence auditable.
- Metadata fields: use opaque `attributes` and add round-trip tests. Do not
  change core meanings or add plugin semantics to the repository.
- Offline tools: place them under `panocrawler/tools/` with independent IDs and
  consume existing artifacts. State-changing behavior belongs in a Pipeline.
- Visualization: read configured metadata through `/data/info.csv`, never a
  stale runtime copy. Default port is 8765; report an alternate port clearly.

## Known Technical Debt

- `panocrawler/` owns orchestration while `panorama/` owns reusable domain behavior.
- `full` orientation needs real-sample evaluation for interpolation, seams,
  poles, and sharpness.
- Google Maps Platform restrictions for storage, bulk download, ML use, and
  redistribution remain the operator's responsibility.

Do not delete compatibility layers for directory cleanliness. Migrate callers
and tests first, then remove old entry points in a separate change.

## Handoff Completion Standard

Every future handoff must state:

- which Pipeline and Stage IDs changed;
- whether public CLI, CSV schema, or manifest states changed;
- whether real APIs were called, quota consumed, or production data changed;
- which tests and checks ran and their results;
- which worktree changes predated the task;
- unresolved risks, failure points, and recovery instructions.
