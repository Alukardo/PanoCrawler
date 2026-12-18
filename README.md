# PanoCrawler

PanoCrawler uses the official Google Maps Tiles API to discover Street View
panoramas, stitch equirectangular images, and persist their metadata. The main
code path is expressed as numbered pipelines so execution order and failure
location are visible in both code and logs.

## Scene-based acquisition and data management

PanoCrawler supplies ordered, traceable panorama observations for viewpoint
transition research. A scene groups nearby views from one capture session.
Use location, capture time and precision, adjacency, and spacing to identify
candidates. Preserve the original images, order, coordinates, camera poses and
source evidence. Keep inferred continuity distinct from a verified session.

The current roadmap ends at **v1.3.0**. Extend manifests, quality records and
selection rules around the existing download pipeline and image store.

| Version | Scope | Acceptance criteria |
| --- | --- | --- |
| v1.0.0 | Standard acquisition | A tagged source revision builds a verifiable deployment package. |
| v1.1.0 | Scene management | An ordered manifest binds each observation to its source. Missing and conflicting capture evidence remain visible. |
| v1.2.0 | Quality and selection | Verify image integrity and screen each observation for broad blur. One blur boundary excludes the whole scene from new selections. Check lighting, view count and spacing for the intended use. |
| v1.3.0 | Scene access | Rebuild a searchable index from manifests and reviews. Filter eligible scenes, deduplicate results and read selected views in source order. |

For v1.3.0, importing the same manifest twice must produce one indexed entry.
Preserve distinct source records and review revisions when images are shared.
An eligible-scene query must honor exclusions, pending reviews and protected
history. Resolve requested images by reference, verify their hashes on read,
and report missing or changed files. Rebuilding the index from the same inputs
must reproduce the same results without duplicating the image collection.
Further extensions follow concrete research needs.

## Migrating to 1.0.0

Use `python -m panocrawler` in place of `main.py`. Move core settings from
`config.yaml` to `config/core.yaml` or pass `--config PATH` before the command.
Use `train-pairs`, `audit`, `quality` and `visualize` for the former standalone
tools. Check `PANOCRAWLER_IMAGES_ROOT` before processing existing data.
Training pairs require ready sequences in the sequence manifest.
The training exporter screens all available members before pairing. When
using a filtered input, keep the complete info.csv beside the sequence
manifest so omitted views participate in whole-scene blur screening.

## Release deployment

Build a clean release with `python build_release.py v1.0.0 /path/to/output`.
The output directory must be new. The builder exports the specified Git commit
and records each file's size and SHA-256. Install requirements in the target
environment. Keep service configuration, credentials and job data outside
the release directory. On POSIX, verify the release without collecting data:

```bash
python -B run_acquisition.py --service-config /path/to/service.json --verify
```

The service JSON points to a `runtime_lock` JSON with `python_version` and
a `packages` mapping of installed distributions to exact versions. Acquisition
also uses `credential_file` (private dotenv), `seed_metadata`, `seed_metadata_sha256`,
`proxy_url`, `jobs_root`, `usage_file` and `lock_file`. A separate `--request`
JSON supplies `job_id`, `seed_pano_id`, `max_api_requests` (1–500),
`max_seconds` (1–1800) and `max_candidate_panoramas` (3–20).

## Setup

Use the project virtual environment and configure `GOOGLE_API_KEY` in `.apikey`
or the environment:

```bash
.venv/bin/python -m pip install -r requirements.txt
```

Runtime settings are grouped under `config/`; the default core file is
`config/core.yaml`.

## Project layout

```text
config/                 runtime configuration
panocrawler/core/       stable download and persistence boundaries
panocrawler/pipeline/   numbered DL/SQ workflows
panocrawler/tools/      training, audit, revalidation, quality, visualization
panorama/               low-level panorama implementations and public API
web/visualization/      browser assets
tests/                  automated verification
```

## Ordinary downloads

```bash
.venv/bin/python -m panocrawler download --random
.venv/bin/python -m panocrawler download --location 25.0457 121.5113
.venv/bin/python -m panocrawler download --pano-id PANO_ID
```

The `DownloadPipeline` runs DL-01 through DL-11:

```text
request -> official metadata -> tile plan -> download/stitch
        -> crop/resize -> orientation -> validate -> PNG -> info.csv
```

The configured production orientation mode is `none`. `heading` performs a
horizontal wrap shift; experimental `full` performs spherical heading, pitch,
and roll reprojection.

Random downloads use a deterministic geographic grid instead of independent
random coordinates. Regions advance at comparable coverage ratios, grid cells
do not repeat, and interrupted cells are retried from
`runtime/search_coverage.json`. Discovery calls are batched through official
`panoIds` requests (up to 100 coordinates per request), and duplicate pano IDs
within a batch are downloaded only once.

The final summary reports grid coverage, pending cells, duplicate-hit ratio,
consecutive searches without a new panorama, and per-outcome counts. This
provides measurable, reproducible coverage of the configured regions; it does
not prove discovery of every panorama in Google's changing dataset. Smaller
`crawl_grid_spacing_meters` values increase sampling density and API cost.

## Verified sequences

```bash
.venv/bin/python -m panocrawler sequence
.venv/bin/python -m panocrawler sequence --location 25.0457 121.5113
```

Sequence settings live in `config/sequence.yaml`. SequencePipeline discovers an
anchor, expands official links, validates and prunes the graph, persists the
plan, and calls the complete DownloadPipeline for each eligible member.

Edges require mutual official links and matching non-empty dates. Distances up
to 12m use the normal gate; 12-15m requires reciprocal link headings within
10 degrees. Components of two panoramas are retained as `review_only`; eligible
sequences contain 3-20 members. These are inferred continuous sequences, not
Google-provided vehicle or capture-session identifiers.

Outputs:

```text
info.csv
sequence_edges.csv
sequence_manifest.csv
runtime/official_streetview_metadata.json
runtime/google_api_usage.json
runtime/search_coverage.json
runtime/sequence_search_coverage.json
```

Images and CSV files use temporary files and atomic replacement. A PNG saved
without its metadata is repaired on the next download attempt.

Sequence searches without `--location` use the same grid algorithm with an
independent `runtime/sequence_search_coverage.json` progress file, so the
optional sequence workflow cannot consume ordinary-download coverage. The CLI
also reports how often linked-metadata collection reached
`sequence_candidate_limit`, because a truncated candidate graph can hide valid
branches. Changing region names/bounds or `crawl_grid_spacing_meters` is
intentionally rejected while an affected coverage state is present. Back up
and migrate or explicitly remove only the relevant coverage JSON before
starting a new coverage definition; do not remove the quota or metadata cache.

## Offline tools

```bash
.venv/bin/python -m panocrawler train-pairs
.venv/bin/python -m panocrawler audit --gap-threshold-meters 12
.venv/bin/python -m panocrawler revalidate --limit 2000 --max-live-requests 0
.venv/bin/python -m panocrawler quality
.venv/bin/python -m panocrawler visualize
```

Training settings live in `config/training.yaml`. Audit, revalidation, quality,
and visualization consume crawler artifacts and do not participate in download
or sequence state transitions.

Agents should read [AGENTS.md](AGENTS.md) for numbered stages, persistence and
recovery rules, architecture boundaries, and production-data safety guidance.

## Tests

```bash
.venv/bin/python -m pip install -r config/requirements-dev.txt
.venv/bin/python -m pytest -q
```

The unified `python -m panocrawler` interface is the only supported workflow
entry point.

## Policy note

Google Maps Platform applies separate restrictions to Street View storage,
bulk downloading, and machine-learning use. Using the official API does not by
itself grant permission for training or redistribution.

## Scene review at acquisition export

The bounded launcher keeps raw downloads and the private provider cache under
`collection/`. It writes the delivery under `dataset/`, verifies it, then
publishes the archive. Each ready sequence is a **candidate group**. Its
`scenes/<sequence_id>/review-v2.json` covers all views, image and evidence
hashes, adjacent steps, pose (CSV pitch preserves provider tilt), observed
dates, image checks and intermediate-view geometry. Delivery includes only
selected provider fields. Preserve attribution when displaying imagery.

Run the read-only check on an unpacked package using an independently recorded
producer release digest. Optional service configuration supplies trusted pins.

```sh
python -B run_acquisition.py --verify-package "$PACKAGE" --expected-release "$RELEASE_SHA256"
```

The JSON output binds each review to the package digest. Retain that digest
outside the package to detect replacement of the entire manifest and payload.
Older acquisition packages are reviewed in memory. Legacy CSV collections
return counts and a review requirement. Preserve original inputs and prior
reviews, including groups with device defects or earlier research use.

### Capture evidence

Street View [metadata](https://developers.google.com/maps/documentation/tile/streetview)
can supply a date and neighboring panoramas. Keep the available date precision.
Request sessions authorize API calls. Cache time and export time describe data
handling. Copyright years describe attribution. None identifies a shared shoot.

Only register independently authenticated public capture records in the private
service config's `capture_sources` mapping. Each key is a sequence ID. Its value
contains a local `path` and independently recorded `sha256`. The source JSON has
exactly three fields:

- `basis` is `provider_capture_sequence` or `recorded_capture_session`.
- `session_id` identifies the original shoot.
- `observations` lists every `pano_id` in sequence order with `captured_at` and
  `time_precision`. Use timezone-aware ISO timestamps with `second` or
  `subsecond`, or null and `unknown` for missing timestamps.

The exporter checks the pin and copies the original public record verbatim as
`source.json`, linked by `capture-session.json`. Missing evidence leaves a group
pending. A reader without the external pin flags the source for verification.
Keep the underlying provider or device log under the operator's control.

For offline verification pass `--capture-pins FILE` with a separate JSON file
outside the unpacked package. Share only sequence IDs and digest values with
the receiver. The existing `--service-config` option also resolves the independent
`capture_sources[sequence_id].sha256` pin. Hash the exact bytes of the file
named by `capture-session.json` in its `source` field. Both files must be bound
by the acquisition manifest. The verifier computes `capture_status` at read
time. Only `verified` exposes the session reference and precise timestamps.

| Status | Meaning |
|---|---|
| verified | The ordered source matches the independent digest and passes consistency checks. |
| inferred | Shared provider date, reciprocal adjacency, distinct views and spacing support continuity. |
| unknown | Evidence or an independent pin is missing. |
| conflict | The pin differs or provider dates disagree across views. |

A broken manifest or invalid session contract stops verification. Consumers must
recheck their own pins before using timestamps. All groups still require review.

### Advisory checks

Review endpoint progress, cross-track distance and the original views together.
The initial off-axis flag uses 10% of endpoint distance. The image screen uses
32 tiles. Low contrast (standard deviation below 8 grayscale levels) is recorded
separately. Version 2 triggers a blur review when at least four of the lower
16 tiles have sufficient contrast and both horizontal and vertical second-difference
standard deviations below 4. Version 1 keeps its original whole-image horizontal
screen for replay. A mean luma spread above 30 triggers
lighting review. These are triage settings. Confirm scene boundaries, shadows,
texture and equipment defects visually. The receiving project manages historical
use, reference eligibility and experiment decisions.

## Offline scene selection (1.2 development)

After whole-scene acquisition, run the verifier with a separately reviewed
JSON file and a fresh revision path outside the package. Use a trusted release
digest and the optional external capture pins described above.

```sh
python -B run_acquisition.py --verify-package "$PACKAGE" --expected-release "$RELEASE_SHA256" \
  --capture-pins "$PINS" --scene-review "$REVIEW" --selection-output selection-0001.json
```

Start from the matching scene in the verification output. Set the independent
review schema to `schema_version: 1`. Keep the exact `sequence_id`, `package_sha256`,
`expected_release` and `ordered_observation_ids`. Supply `historical_use`
(`used`, `frozen`, `unknown`, or `none_found`) and `historical_review_basis`.
Used or frozen inputs, including `frozen: true`, are protected as a group.
The caller supplies history from the research registry.

- Record `reviewer` and `basis` in both review sections. After checking place,
  season and construction, set `spatial_review.status` to `confirmed_nearby` and
  `spatial_review.changes` to `consistent` only when supported. Review lighting
  separately in `quality_review.illumination`.
- Label every ID in `quality_review.observations`. Keep `clear` and `low_texture`.
  Preserve `capture_defect` as a system limitation. Use `large_blur` for confirmed
  severe blur. Optional `quality_review.blur_evidence` records region and reason
  by ID. Other unreviewed observations remain pending.
- For `selection.purpose: triplet` (default), specify `held_out_ids` and a task-specific `max_cross_track_m`.
  Only consecutive triples with a reserved middle point and two non-reserved
  endpoints count. Geometry candidates are reported separately from eligible
  counts. Each qualifying segment must meet `min_triplets` (default 1).
- For continuous playback use `selection.purpose: route` on a route with no
  reserved references. Omit the triplet settings. For a requested sequence of
  eight consecutive transitions, set `min_contiguous_points` to 9.
- Both purposes support `stratum` (`standard` or `difficult`), `max_spacing_m`
  (default 15), and `min_route_coverage` (default 0 across the original route).
  Set `min_contiguous_points` (default 3) and `min_segment_length_m` (default 0)
  from the task. Each segment must independently meet both bounds.
  `eligible_segment_indices` uses zero-based positions in `metrics.segments`
  and `metrics.segment_metrics`. Only eligible segments contribute to the
  eligible triplet count. Defaults describe structural feasibility.

Each retained edge must be an original reciprocal neighbor pair with consistent
distance. Missing points break the chain. Coverage is retained edge length
divided by original route length. Gaps measure original route distance between
disconnected retained points. Inspect segments and gaps before deciding on
targeted recollection. Keep the source package and previous selections intact.
The output is a candidate list for research review.

### Whole-scene blur exclusion

The screening unit is one ready sequence. After complete acquisition, any
`possible_blur_boundary` hit excludes that sequence from new research selections.
The package manifest, job result and verification output list affected sequence
IDs and triggering observation IDs under `blur_exclusions`. Collection readiness
describes successful delivery. Consumers must check these exclusions before use.
Older packages are screened in memory during verification.

A reviewed `large_blur` label also excludes the entire sequence. The selection
returns `excluded_blur` with no eligible segments or triplets. Used and frozen
groups retain `protected_history` priority. Preserve all source images and poses.

### Lower-field detail loss

Offline verification returns a separate `detail_loss_screen` per view. For a
1024 × 512 panorama, use 32-pixel tiles in rows 224–479. In each direction
measure the fraction of neighboring grayscale pixels differing by more than
two levels. The larger fraction must drop from at least 8% to at most 1%
two tile rows below and remain low for one more tile row. Eight consecutive
affected columns, including across the panorama seam, prompt visual review.
Check lane paint, wheel edges and paving joints against neighboring views.
This advisory signal leaves archived reviews and human selection decisions intact.

The whole-scene screening signal `detail_loss_screen[pano_id].boundary` estimates
where detail disappears. In each 32-pixel column, scan rows 288–432 every
8 pixels. Record the first row where edge density above (32 rows) reaches
8% and density below (48 rows) stays at or below 1% on average.
`onset_y_by_column` uses zero-based pixels from the top and null for missing
transitions. Adjacent heights may differ by up to 32 pixels, including across
the seam. `possible_blur_boundary` indicates at least eight coherent columns.
Inspect the original image for remaining road markings, clipping and camera
occlusion. The coordinates are approximate. This conservative filter can discard clear views.

## Offline scene index (1.3 development)

Keep a private inventory JSON outside the packages. All paths in the inventory
are relative to that file. Obtain package and release digests from the trusted
handoff. Use the original reviewed JSON files accepted by `--scene-review`.
For example, replace the placeholders in this inventory:

```json
{
  "schema_version": 1,
  "sources": [
    {
      "root": "packages/route-a",
      "sha256": "<acquisition-manifest.json SHA-256>",
      "release": "<producer release SHA-256>",
      "pins": "reviews/pins.json",
      "reviews": [
        {"revision": 1, "path": "reviews/route-a.json", "sha256": "<review SHA-256>"}
      ]
    }
  ]
}
```

Omit pins or reviews to inventory pending scenes. For an older collection
supply `root`, `legacy: true` and `sha256` of info.csv. Legacy groups appear
under `legacy_review_required`. Keep all review revisions in the inventory.
Revision numbers increase per sequence. The newest review for each purpose
controls that purpose. Unresolved history, location and quality checks apply
to the entire scene. A reserved evaluation image cannot also be a route input,
even when it appears in another package with the same image hash. Rebuild
catalogs made with earlier selection rules. Frozen and previously used records
stay protected.
Repeated package digests share one entry per sequence. Separate packages
retain provenance, including when images have the same hash.

```sh
python -m panocrawler scenes build inventory.json --index scenes.json
python -m panocrawler scenes query --index scenes.json --purpose route --min-points 9 --max-spacing 12
python -m panocrawler scenes query --index scenes.json --stratum difficult
python -m panocrawler scenes query --index scenes.json --status all
python -m panocrawler scenes read "$SCENE_ID" "$PANO_ID" --purpose route --segment 0 --index scenes.json > view.png
```

Use the returned scene `id`, segment `index` and its ordered `ids` in the read
command. The Python API `panocrawler.tools.scene_index.read_views` accepts
multiple IDs and returns unique observations and verified PNG bytes in source
order. Keep the index private alongside the inventory. Rebuild after changing
the inventory, manifests, pins or reviews. Failed builds preserve the previous
index. Image contents are read during validation and on requested reads only.
