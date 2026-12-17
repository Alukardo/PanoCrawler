"""Build a non-destructive route selection from a verified package and human review."""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import tempfile
from pathlib import Path

from .scene_package import read, unique_fields
from .scenes import check, digest, distance, table


def documented(section):
    return all(
        isinstance(section.get(k), str) and section[k].strip().lower() not in {"", "pending"}
        for k in ("reviewer", "basis")
    )


def verified_steps(root, scene):
    """Retain original one-step edges only, with reciprocal provider evidence."""
    path = root / "provider-metadata.json"
    if not path.exists():
        return set()
    for member in (path, root / "sequence_edges.csv"):
        check(digest(member) == scene["evidence_sha256"][member.name], "evidence changed")
    cache = read(path)
    links = {
        pid: {item["panoId"] for item in entry["metadata"].get("links", [])}
        for pid, entry in cache.items()
    }
    steps = set()
    for edge in table(root / "sequence_edges.csv"):
        if edge["sequence_id"] != scene["sequence_id"]:
            continue
        a, b = edge["from_pano_id"], edge["to_pano_id"]
        i = min(int(edge["from_step"]), int(edge["to_step"]))
        gap = scene["adjacency"][i]["distance_m"]
        if (
            0 < gap <= 15
            and math.isclose(gap, float(edge["distance_m"]), abs_tol=0.05)
            and a in links.get(b, ())
            and b in links.get(a, ())
        ):
            steps.add(i)
    return steps


def gap_review(scene, start, end, actions, verified, maximum, references):
    """Assess a shortcut without adding an edge to the observed route."""
    points = scene["observations"]
    left, right = points[start], points[end]
    a, b = left["coordinates"], right["coordinates"]
    span = distance(a, b)
    skipped = points[start + 1 : end]
    reasons = []
    if not skipped:
        reasons.append("original_edge_unavailable")
    if any(actions[p["pano_id"]] != "exclude_from_selection" for p in skipped):
        reasons.append("not_confirmed_blur")
    if any(i not in verified for i in range(start, end)):
        reasons.append("unverified_original_path")
    if any(p["pano_id"] in references for p in points[start : end + 1]):
        reasons.append("reserved_observation")
    if not 0 < span <= maximum:
        reasons.append("span_out_of_range")
    previous = 0
    trajectory = []
    for point in skipped:
        progress = offset = None
        if span:
            length = distance(a, point["coordinates"])
            remaining = distance(point["coordinates"], b)
            progress = (length**2 + span**2 - remaining**2) / (2 * span**2)
            offset = math.sqrt(max(0, length**2 - (span * progress) ** 2))
            if not previous < progress < 1:
                reasons.append("nonmonotonic_path")
            if offset > span * 0.1:
                reasons.append("off_axis_path")
            previous = progress
        trajectory.append(
            {
                "pano_id": point["pano_id"],
                "coordinates": point["coordinates"],
                "pose": point["pose"],
                "progress": progress,
                "cross_track_m": offset,
            }
        )
    return {
        "direct_distance_m": span,
        "intermediate_poses": trajectory,
        "reconnection": "keep_split" if reasons else "geometry_review_required",
        "reasons": sorted(set(reasons)),
    }


def route_metrics(scene, accepted, steps, references, max_offset):
    ids = scene["ordered_observation_ids"]
    points = scene["observations"]
    lengths = [e["distance_m"] for e in scene["adjacency"]]
    segments = []
    retained = []
    gaps = []
    previous = None
    for i, pid in enumerate(ids):
        if pid not in accepted:
            continue
        if previous is None or previous != i - 1 or previous not in steps:
            segments.append([])
            if previous is not None:
                gaps.append(
                    {"between": [ids[previous], pid], "route_length_m": sum(lengths[previous:i])}
                )
        else:
            retained.append(lengths[previous])
        segments[-1].append(i)
        previous = i

    triples = []
    details = []
    for segment in segments:
        distances = lengths[segment[0] : segment[-1]]
        start = len(triples)
        for n in range(1, len(segment) - 1):
            a, m, b = segment[n - 1 : n + 2]
            if ids[m] not in references or ids[a] in references or ids[b] in references:
                continue
            baseline = distance(points[a]["coordinates"], points[b]["coordinates"])
            if baseline <= 0:
                continue
            progress = (lengths[a] ** 2 + baseline**2 - lengths[m] ** 2) / (2 * baseline**2)
            offset = math.sqrt(max(0, lengths[a] ** 2 - (progress * baseline) ** 2))
            if 0 < progress < 1 and max_offset is not None and offset <= max_offset:
                triples.append(
                    {
                        "endpoints": [ids[a], ids[b]],
                        "reference": ids[m],
                        "progress": progress,
                        "cross_track_m": offset,
                    }
                )
        details.append(
            {
                "point_count": len(segment),
                "length_m": sum(distances),
                "max_spacing_m": max(distances, default=None),
                "triplet_count": len(triples) - start,
            }
        )
    total = sum(lengths)
    return {
        "original_count": len(ids),
        "quality_accepted_count": len(accepted),
        "quality_accepted_ratio": len(accepted) / len(ids),
        "segments": [[ids[i] for i in group] for group in segments],
        "segment_metrics": details,
        "longest_segment_count": max(map(len, segments), default=0),
        "median_spacing_m": statistics.median(retained) if retained else None,
        "max_spacing_m": max(retained, default=None),
        "route_length_m": total,
        "covered_length_m": sum(retained),
        "route_coverage": sum(retained) / total if total else None,
        "gaps": gaps,
        "max_gap_m": max((g["route_length_m"] for g in gaps), default=None),
        "geometric_triplets": triples,
    }


def qualifying_segments(metrics, policy):
    """Require the requested observations and span on one uninterrupted path."""
    route = policy.get("purpose") == "route"
    points = policy.get("min_contiguous_points", 3)
    length = policy.get("min_segment_length_m", 0)
    count = policy.get("min_triplets", 0 if route else 1)
    check(type(points) is int and points >= 3, "invalid continuous point count")
    check(
        type(length) in (int, float) and math.isfinite(length) and length >= 0, "invalid segment length"
    )
    check(type(count) is int and (count == 0 if route else count >= 1), "invalid triplet count")
    return [
        i
        for i, detail in enumerate(metrics["segment_metrics"])
        if detail["point_count"] >= points
        and detail["length_m"] >= length
        and detail["triplet_count"] >= count
    ]


def select(root, package, review):
    check(
        package["status"] == "integrity_verified" and review["schema_version"] == 1,
        "verified acquisition and version 1 review required",
    )
    (scene,) = [s for s in package["scenes"] if s["sequence_id"] == review["sequence_id"]]
    for field in ("package_sha256", "expected_release", "ordered_observation_ids"):
        check(scene[field] == review[field], "review identity mismatch")
    ids = scene["ordered_observation_ids"]
    history = review["historical_use"]
    check(history in {"used", "unknown", "none_found", "frozen"}, "invalid history")
    frozen = review.get("frozen", False)
    check(type(frozen) is bool, "invalid frozen status")
    protected = history in {"used", "frozen"} or frozen
    quality = review["quality_review"]
    labels = quality["observations"]
    check(
        set(labels) == set(ids)
        and set(labels.values())
        <= {"unreviewed", "low_texture", "clear", "large_blur", "capture_defect"},
        "invalid quality labels",
    )
    policy = review.get("selection", {})
    purpose = policy.get("purpose", "triplet")
    check(purpose in {"triplet", "route"}, "invalid selection purpose")
    stratum = policy.get("stratum", "standard")
    check(stratum in {"standard", "difficult"}, "invalid scene stratum")
    references = policy.get("held_out_ids", [])
    check(
        isinstance(references, list)
        and len(set(references)) == len(references)
        and set(references) <= set(ids),
        "invalid held-out IDs",
    )
    limit = policy.get("max_cross_track_m")
    check(
        limit is None or (type(limit) in (float, int) and math.isfinite(limit) and limit >= 0),
        "invalid cross-track tolerance",
    )
    blockers = []
    history_basis = review.get("historical_review_basis")
    if (
        history != "none_found"
        or not isinstance(history_basis, str)
        or history_basis.strip().lower() in {"", "pending"}
    ):
        blockers.append("history")
    if protected:
        blockers.append("protected")
    if scene["capture_status"] != "verified":
        blockers.append("capture")
    spatial = review["spatial_review"]
    if spatial["status"] != "confirmed_nearby" or not documented(spatial):
        blockers.append("location")
    if quality["illumination"] != "consistent" or not documented(quality):
        blockers.append("illumination_or_review")
    if spatial.get("changes", "unreviewed") != "consistent":
        blockers.append("season_or_construction_review")
    if "duplicate_view" in scene["flags"]:
        blockers.append("duplicate_view")
    if purpose == "route":
        check(not references and limit is None, "route selection cannot consume held-out views")
    elif limit is None or not references:
        blockers.append("evaluation_policy")
    observations = []
    accepted = set()
    for p in scene["observations"]:
        pid = p["pano_id"]
        label = labels[pid]
        action = "pending"
        detail = quality.get("blur_evidence", {}).get(pid, {})
        if protected:
            action = "protected"
        elif documented(quality):
            if label in {"clear", "low_texture"}:
                accepted.add(pid)
                action = "retain"
            elif label == "capture_defect":
                action = "system_limitation"
            elif label == "large_blur" and all(
                isinstance(detail.get(k), str) and detail[k].strip().lower() not in {"", "pending"}
                for k in ("region", "reason")
            ):
                action = "exclude_from_selection"
        if action == "pending" and "pending_observations" not in blockers:
            blockers.append("pending_observations")
        observations.append(
            {
                "pano_id": pid,
                "image_sha256": p["image_sha256"],
                "label": label,
                "detail_loss_screen": scene["detail_loss_screen"][pid],
                "action": action,
                "blur_evidence": detail,
            }
        )
    metrics = None
    eligible = []
    if not protected:
        steps = verified_steps(root, scene)
        maximum = policy.get("max_spacing_m", 15)
        minimum = policy.get("min_route_coverage", 0)
        check(type(maximum) in (int, float) and 0 < maximum <= 15, "invalid spacing")
        check(type(minimum) in (int, float) and 0 <= minimum <= 1, "invalid coverage")
        original_steps = steps
        steps = {i for i in steps if scene["adjacency"][i]["distance_m"] <= maximum}
        metrics = route_metrics(scene, accepted, steps, set(references), limit)
        actions = {o["pano_id"]: o["action"] for o in observations}
        positions = {pid: i for i, pid in enumerate(ids)}
        for gap in metrics["gaps"]:
            start, end = (positions[pid] for pid in gap["between"])
            gap.update(gap_review(scene, start, end, actions, original_steps, maximum, set(references)))
        if metrics["route_coverage"] is None or metrics["route_coverage"] < minimum:
            blockers.append("insufficient_coverage")
        qualifying = qualifying_segments(metrics, policy)
        if not qualifying and "evaluation_policy" not in blockers:
            blockers.append(
                "insufficient_continuous_route" if purpose == "route" else "insufficient_triplets"
            )
        if not blockers:
            eligible = qualifying
    disposition = "hold"
    if protected:
        disposition = "protected_history"
    elif not blockers:
        disposition = (
            "segment_candidate"
            if len(metrics["segments"]) > 1 or len(accepted) < len(ids)
            else "scene_candidate"
        )
    return {
        "schema_version": 1,
        "frozen": frozen,
        "stratum": stratum,
        "system_limitation_ids": [pid for pid in ids if labels[pid] == "capture_defect"],
        "historical_use_basis": history_basis,
        "spatial_review": spatial,
        "sequence_id": scene["sequence_id"],
        "ordered_observation_ids": ids,
        "package_sha256": package["package_sha256"],
        "producer_release": package["expected_release"],
        "capture_status": scene["capture_status"],
        "illumination": quality["illumination"],
        "historical_use": history,
        "quality_reviewer": quality.get("reviewer"),
        "quality_basis": quality.get("basis"),
        "selection": policy,
        "observations": observations,
        "metrics": metrics,
        "purpose": purpose,
        "eligible_segment_indices": eligible,
        "eligible_triplet_count": sum(metrics["segment_metrics"][i]["triplet_count"] for i in eligible),
        "blockers": blockers,
        "disposition": disposition,
    }


def write_selection(root: Path, package, review_path: Path, output: Path):
    root = root.resolve()
    check(not output.resolve().is_relative_to(root), "output must be outside package")
    raw = review_path.read_bytes()
    result = select(root, package, json.loads(raw, object_pairs_hook=unique_fields))
    result["review_sha256"] = hashlib.sha256(raw).hexdigest()
    payload = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    # Atomically publish a complete revision without overwriting a concurrent writer.
    with tempfile.NamedTemporaryFile(dir=output.parent, mode="w") as tmp:
        tmp.write(payload)
        tmp.flush()
        os.link(tmp.name, output)
    return result
