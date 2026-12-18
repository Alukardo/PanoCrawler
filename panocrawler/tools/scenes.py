"""Producer-side scene evidence and repeatable, advisory whole-group checks."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from panorama.sequence_graph import coordinate_distance_meters as distance


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def identifier(value):
    check(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,160}", value), "invalid identifier")
    check(not value.startswith(("AIza", "ghp_", "github_pat_")), "private identifier")
    return value


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def public_metadata(cache, ids):
    """Project the provider cache onto public evidence fields, excluding URLs."""
    result = {}
    for pid in ids:
        if pid not in cache:
            continue
        entry = cache[pid]
        raw = entry["metadata"]
        check(raw["panoId"] == pid, "provider identity conflict")
        fields = {"panoId": pid}
        for key in (
            "lat",
            "lng",
            "heading",
            "tilt",
            "roll",
            "originalLat",
            "originalLng",
            "originalElevationAboveEgm96",
            "imageWidth",
            "imageHeight",
        ):
            if key in raw:
                check(isinstance(raw[key], (float, int)) and math.isfinite(raw[key]), "invalid metadata")
                fields[key] = raw[key]
        if raw.get("date"):
            check(re.fullmatch(r"\d{4}-\d\d(-\d\d)?", raw["date"]), "invalid date")
            fields["date"] = raw["date"]
        if raw.get("copyright"):
            check(not re.search(r"[/\\@?=]|AIza[\w-]{35}", raw["copyright"]), "non-public attribution")
            fields["copyright"] = raw["copyright"]
        fields["links"] = [
            {"panoId": identifier(link["panoId"]), "heading": float(link.get("heading", 0))}
            for link in raw.get("links", [])
        ]
        result[pid] = {"metadata": fields, "cached_at": int(entry["cached_at"])}
    return result


def capture_record(source, sequence, rows):
    ids = [r["pano_id"] for r in rows]
    check(set(source) == {"basis", "session_id", "observations"}, "unexpected source fields")
    check(
        source["basis"] in {"provider_capture_sequence", "recorded_capture_session"},
        "capture basis required",
    )
    session = identifier(source["session_id"])
    check(
        session not in [sequence, *ids] and session.lower() not in {"unknown", "pending"},
        "capture session identity required",
    )
    observations = source["observations"]
    check([o["pano_id"] for o in observations] == ids, "capture order conflict")
    previous = None
    for item, row in zip(observations, rows):
        check(set(item) == {"pano_id", "captured_at", "time_precision"}, "unexpected observation fields")
        stamp, precision = item["captured_at"], item["time_precision"]
        if stamp is None and precision == "unknown":
            continue
        check(
            precision in {"second", "subsecond"}
            and isinstance(stamp, str)
            and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?(Z|[+-]\d\d:\d\d)", stamp)
            and ("." in stamp) == (precision == "subsecond"),
            "invalid capture precision",
        )
        instant = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        check(instant.date().isoformat().startswith(row["date"]), "capture date conflict")
        check(previous is None or previous <= instant, "capture chronology conflict")
        previous = instant
    return dict(
        schema_version=1,
        basis=source["basis"],
        session_id=session,
        sequence_id=sequence,
        ordered_observation_ids=ids,
        source=f"scenes/{sequence}/source.json",
    )


def loss_boundary(pixels):
    """Locate sustained detail loss in 32-pixel columns, sampling every 8 rows."""
    # Keep isolated markings visible: a sharp stripe in either direction
    # contributes to the edge count, even on an otherwise smooth surface.
    bands = pixels[224:480].astype(np.float32).reshape(256, 32, 32)
    dx = (np.abs(np.diff(bands, axis=2)) > 2).mean(axis=2)
    dy = (np.abs(np.diff(bands, axis=0)) > 2).mean(axis=2)

    # Only count vertical differences entirely inside each comparison window.
    def density(start, stop):
        return np.maximum(dx[start:stop].mean(axis=0), dy[start : stop - 1].mean(axis=0))

    boundary = np.full(32, -1, dtype=int)
    for row in range(64, 209, 8):
        above = density(row - 32, row)
        below = density(row, row + 48)
        onset = (above >= 0.08) & (below <= 0.01) & (boundary < 0)
        boundary[onset] = row + 224

    # A coherent front can wrap at the panorama seam.
    previous = -1
    longest = run = 0
    for y in boundary.tolist() * 2:
        if y < 0:
            run = 0
        elif previous >= 0 and abs(y - previous) <= 32:
            run = min(run + 1, 32)
        else:
            run = 1
        longest = max(longest, run)
        previous = y
    return {
        "onset_y_by_column": [None if y < 0 else y for y in boundary.tolist()],
        "coherent_columns": longest,
        "possible_blur_boundary": longest >= 8,
    }


def detail_loss(pixels):
    """Screen 1024x512 panoramas for broad lower-field loss of fine edges."""
    # Compare vertical bands above the nadir. Count sharp transitions in both
    # directions so lane markings and pavement joints can interrupt a flat run.
    tiles = pixels[224:480].reshape(8, 32, 32, 32).transpose(0, 2, 1, 3)
    texture = np.maximum(
        (np.abs(np.diff(tiles, axis=2)) > 2).mean(axis=(2, 3)),
        (np.abs(np.diff(tiles, axis=3)) > 2).mean(axis=(2, 3)),
    )
    smooth = texture <= 0.01
    transitions = smooth[2:-1] & smooth[3:] & (texture[:-3] >= 0.08)
    # Neighboring columns may lose detail at different heights on a curved road.
    mask = transitions.any(axis=0)
    longest = run = 0
    for active in np.tile(mask, 2):
        run = run + 1 if active else 0
        longest = max(longest, run)
    return {
        "transition_columns": int(mask.sum()),
        "longest_run": min(longest, 32),
        "possible_detail_loss": longest >= 8,
        "boundary": loss_boundary(pixels),
    }


def image_metrics(path, version, *, screen=False):
    with Image.open(path) as image:
        check(image.format == "PNG" and image.size == (1024, 512), "invalid panorama")
        image.verify()
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L"), dtype=float)
    tiles = pixels.reshape(4, 128, 8, 128).transpose(0, 2, 1, 3)
    contrast = tiles.std(axis=(2, 3))
    detail = np.diff(tiles, n=2, axis=3).std(axis=(2, 3))
    soft = (contrast >= 8) & (detail < 4)
    if version >= 2:
        vertical = np.diff(tiles, n=2, axis=2).std(axis=(2, 3))
        soft = soft[2:] & (vertical[2:] < 4)
    metrics = dict(
        mean_luma=round(float(pixels.mean()), 2),
        low_texture_tiles=int((contrast < 8).sum()),
        soft_detail_tiles=int(soft.sum()),
    )

    if screen:
        metrics["detail_loss"] = detail_loss(pixels)
    return metrics


def review(root, sequence, rows, edges, images, cache, source, version, *, screen=False):
    ids = [r["pano_id"] for r in rows]
    check(len(ids) >= 3 and len(set(ids)) == len(ids), "invalid membership")
    coords = [(float(r["lat"]), float(r["lon"])) for r in rows]
    check(all(abs(a) <= 90 and abs(b) <= 180 for a, b in coords), "invalid coordinates")
    pairs = set()
    flags = set()
    for edge in edges:
        a, b = int(edge["from_step"]), int(edge["to_step"])
        check(
            0 <= a < len(ids)
            and 0 <= b < len(ids)
            and abs(a - b) == 1
            and ids[a] == edge["from_pano_id"]
            and ids[b] == edge["to_pano_id"],
            "edge mismatch",
        )
        pairs.add(min(a, b))
        gap = distance(coords[a], coords[b])
        if gap > 15 or not math.isclose(gap, float(edge["distance_m"]), abs_tol=0.05):
            flags.add("spacing_review")
    check(len(edges) == len(pairs) == len(ids) - 1, "incomplete edges")
    points = []
    for i, row in enumerate(rows):
        pid = identifier(ids[i])
        image = images[pid]
        check(
            int(row["step_index"]) == image["step_index"] == i
            and image["sequence_id"] == sequence
            and image["path"] == f"pano/{pid}.png"
            and image["capture_date"] == row["date"],
            "image order or identity conflict",
        )
        metrics = image_metrics(root / image["path"], version, screen=screen)
        check(
            (image["quality"]["width"], image["quality"]["height"]) == (1024, 512), "dimension mismatch"
        )
        if metrics["soft_detail_tiles"] >= (8 if version == 1 else 4):
            flags.add("possible_large_blur")
        entry = cache.get(pid)
        if not entry:
            flags.add("missing_provider_metadata")
        else:
            raw = entry["metadata"]
            check(
                raw["panoId"] == pid
                and raw.get("date", "") == row["date"]
                and distance(coords[i], (float(raw["lat"]), float(raw["lng"]))) < 0.1,
                "provider observation conflict",
            )
            links = {link["panoId"] for link in raw.get("links", [])}
            if not set(ids[max(0, i - 1) : i] + ids[i + 1 : i + 2]) <= links:
                flags.add("adjacency_review")
        pose = {k: float(row[k]) if row.get(k) else None for k in ("heading", "pitch", "roll")}
        if entry:
            for field, key in (("heading", "heading"), ("pitch", "tilt"), ("roll", "roll")):
                if key in raw and pose[field] is not None:
                    check(math.isclose(float(raw[key]), pose[field], abs_tol=1e-5), "pose mismatch")
        date = row["date"]
        point = dict(
            pano_id=pid,
            step_index=i,
            coordinates=coords[i],
            pose=pose,
            image_sha256=image["sha256"],
            quality=metrics,
            provider_date=date or None,
            provider_precision={7: "month", 10: "day"}.get(len(date), "unknown"),
            provider_source="provider-metadata.json" if entry else None,
            cached_at=entry["cached_at"] if entry else None,
            captured_at=None,
            time_precision="unknown",
        )
        if source:
            point.update(source["observations"][i])
        points.append(point)
    brightness = [p["quality"]["mean_luma"] for p in points]
    if max(brightness) - min(brightness) > 30:
        flags.add("illumination_review")
    baseline = distance(coords[0], coords[-1])
    distinct = len(set(coords)) == len(ids) == len({p["image_sha256"] for p in points})
    if not distinct:
        flags.add("duplicate_view")
    candidates = []
    previous = 0
    if baseline and distinct:
        for p, coord in zip(points[1:-1], coords[1:-1]):
            length = distance(coords[0], coord)
            t = (length**2 + baseline**2 - distance(coord, coords[-1]) ** 2) / (2 * baseline**2)
            offset = math.sqrt(max(0, length**2 - (t * baseline) ** 2))
            p.update(progress=t, cross_track_m=offset)
            if offset > baseline * 0.1:
                flags.add("off_axis_review")
            if previous < t < 1:
                candidates.append(p["pano_id"])
            else:
                flags.add("geometry_review")
            previous = t
    if "geometry_review" in flags:
        candidates.clear()
    if not candidates:
        flags.add("no_independent_intermediate")
    if not source:
        flags.add("capture_session_unverified")
    return dict(
        schema_version=version,
        sequence_id=sequence,
        ordered_observation_ids=ids,
        adjacency=[
            dict(from_step=i, to_step=i + 1, distance_m=distance(a, b))
            for i, (a, b) in enumerate(zip(coords, coords[1:]))
        ],
        capture_evidence=f"scenes/{sequence}/capture-session.json" if source else None,
        endpoints=[ids[0], ids[-1]],
        evaluation_observations=candidates,
        observations=points,
        flags=sorted(flags),
        status="review_required",
        spatial_review=dict(status="unreviewed", reviewer="pending", basis="pending"),
        quality_review=dict(
            illumination="unreviewed",
            reviewer="pending",
            basis="pending",
            observations=dict.fromkeys(ids, "unreviewed"),
        ),
    )
