# PanoCrawler Agent Guide

This document is written for AI coding agents and external automation agents that need to inspect, run, or reuse PanoCrawler safely.

## Project Purpose

PanoCrawler collects Google Street View panoramas, stitches Maps Tile API tiles into equirectangular images, writes metadata to `info.csv`, builds training pairs, and provides local diagnostics/visualization.

The current production dataset is configured for images that are **not heading-aligned**:

```yaml
panorama_orientation_mode: "none"
```

Do not assume saved images have already been heading-shifted unless the target dataset explicitly says so.

## Safe Operating Rules for Agents

- **Use the project virtual environment**: run Python commands with `.venv/bin/python` from the project root.
- **Avoid heredocs**: do not use `python <<'PY' ... PY` or shell heredoc file generation.
- **Avoid accidental data mutation**: `images_root`, `images_dir`, `metadata_path`, and `runtime/` may point to real local datasets.
- **Run tests before committing**: use `.venv/bin/python -m pytest -q`.
- **Use proxy env for every Git command** in this workspace:

```bash
HTTP_PROXY=http://127.0.0.1:7890 \
HTTPS_PROXY=http://127.0.0.1:7890 \
ALL_PROXY=socks5h://127.0.0.1:7890 \
http_proxy=http://127.0.0.1:7890 \
https_proxy=http://127.0.0.1:7890 \
all_proxy=socks5h://127.0.0.1:7890 \
git status --short
```

Do not write proxy settings into global or local Git config unless explicitly requested.

## Core Files

- **`config.yaml`**: crawl mode, output paths, API quota settings, orientation mode, CSV schema.
- **`main.py`**: crawler entry point and metadata writing.
- **`panorama/search.py`**: GeoPhotoService search response parsing and `Panorama` model.
- **`panorama/download.py`**: Maps Tile API session/tile download and main image pipeline.
- **`panorama/panorama_transform.py`**: reusable panorama orientation utilities.
- **`panorama/quality.py`**: quality metrics and orientation-difference metrics.
- **`build_training_pairs.py`**: training pair generation.
- **`integration/sequence_audit.py`**: offline sequence continuity audit.
- **`integration/build_quality_dataset.py`**: image quality dataset builder.
- **`Visualization/`**: local browser visualization.

## Runtime Data Flow

The main download pipeline is:

1. Search nearby panoramas with `search_panoramas()`.
2. Parse `Panorama` metadata including `heading`, `pitch`, `roll`, `date`, `scale`, and tile metadata.
3. Download Maps Tile API tiles.
4. Stitch raw equirectangular canvas.
5. Crop bottom black edge.
6. Resize to configured `output_size`.
7. Apply `PanoramaTransformer` according to `panorama_orientation_mode`.
8. Save PNG and upsert metadata into `info.csv`.

## Orientation Modes

`panorama_orientation_mode` supports three values:

- **`none`**: return a copy of the image with no orientation adjustment.
- **`heading`**: apply heading-only horizontal wrap shift.
- **`full`**: apply one-pass heading + pitch + roll spherical reprojection. This is experimental.

Current project config uses `none` to match the restored external dataset.

## Public Orientation API for External Projects and Agents

The reusable orientation utilities are exposed at both module level and package top level.

Preferred imports:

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

Direct module imports are also valid:

```python
from panorama.panorama_transform import PanoramaTransformer
```

### Heading-only adjustment

```python
img = Image.open("input.png")
adjusted = apply_heading_adjustment(img, heading=180.0)
adjusted.save("heading_adjusted.png")
```

`apply_heading_adjustment()` is a pure low-level operation. It always performs heading wrap shift and does **not** read `config.yaml`.

### Configurable transform

```python
transformer = PanoramaTransformer(orientation_mode="none")
final = transformer.transform(img, heading=90.0, pitch=95.0, roll=359.0)
```

```python
transformer = PanoramaTransformer(orientation_mode="heading")
final = transformer.transform(img, heading=90.0)
```

```python
transformer = PanoramaTransformer(orientation_mode="full")
final = transformer.transform(img, heading=90.0, pitch=95.0, roll=359.0)
```

Use `PanoramaTransformer.from_config(config)` or `get_panorama_transformer()` only when you intentionally want project configuration to control behavior.

### Full spherical reprojection

```python
final = apply_metadata_orientation_adjustment(
    img,
    heading=90.0,
    pitch=95.0,
    roll=359.0,
    resample="bilinear",
)
```

Metadata normalization rules:

- `pitch_delta = pitch - 90`
- `roll_delta = roll` wrapped into `[-180, 180]`
- `heading` is used directly in degrees

Use `resample="nearest"` for exact pure-heading equivalence tests. Use `resample="bilinear"` for smoother full reprojection.

## External-Agent Caveats for `full` Mode

`full` mode is useful for experiments, but do not enable it blindly for production data:

- Google GeoPhotoService `pitch` / `roll` field semantics are not official stable API guarantees.
- Pitch/roll correction requires full spherical reprojection and interpolation.
- It may affect sharpness, seams, poles, and horizon appearance.
- Compare real samples before using it in generated datasets.

## CSV Schema

Current `info.csv` schema:

```text
pano_id, lat, lon, heading, pitch, roll, date, search_point, search_point_id, step_index
```

Legacy rows without `search_point_id` are backfilled as `unknown` by `main.load_info_records()`.

## Quality Metrics

`build_quality_metrics()` returns both legacy and orientation-aware difference fields:

- `orientation_mode`
- `orientation_mean_abs_diff`
- `heading_mean_abs_diff`

`heading_mean_abs_diff` is kept for compatibility. New agents should prefer `orientation_mean_abs_diff`.

## Common Commands

Run tests:

```bash
.venv/bin/python -m pytest -q
```

Run crawler according to config:

```bash
.venv/bin/python main.py
```

Run sequence audit:

```bash
.venv/bin/python -m integration.sequence_audit --gap-threshold-meters 12
```

Build training pairs:

```bash
.venv/bin/python build_training_pairs.py
```

Serve visualization:

```bash
.venv/bin/python -m http.server 8765
```

Open:

```text
http://127.0.0.1:8765/Visualization/
```

## Before Editing

Agents should first inspect:

```bash
HTTP_PROXY=http://127.0.0.1:7890 HTTPS_PROXY=http://127.0.0.1:7890 ALL_PROXY=socks5h://127.0.0.1:7890 http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890 all_proxy=socks5h://127.0.0.1:7890 git status --short --branch
```

Then inspect relevant tests in `tests/test_panorama.py` and update tests for behavior changes.
