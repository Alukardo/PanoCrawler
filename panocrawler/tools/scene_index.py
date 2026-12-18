"""Rebuildable local catalog. All image bytes stay in the source packages."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from .scene_package import load_capture_pins, read, unique_fields, verify_package
from .scene_selection import select
from .scenes import check, digest, identifier, table

FORMAT = "panocrawler-scenes/v1"


def _legacy(root, identity):
    groups = {}
    for row in table(root / "info.csv"):
        sid = row.get("search_point_id") or "unknown"
        groups.setdefault(sid, []).append(row)
    for sid, rows in sorted(groups.items()):
        yield {
            "id": f"{identity}/{sid}",
            "sequence_id": sid,
            "status": "legacy_review_required",
            "capture_status": "unknown",
            "point_count": len(rows),
            "reviews": [],
            "segments": [],
        }


def _entry(root, package, scene, revisions):
    sid = scene["sequence_id"]
    views = {v["pano_id"]: v for v in scene["observations"]}
    entry = {
        "id": scene["scene_id"],
        "sequence_id": sid,
        "package_sha256": package["package_sha256"],
        "producer_release": package["expected_release"],
        "capture_status": scene["capture_status"],
        "status": scene["status"],
        "point_count": len(views),
        "views": list(views.values()),
        "blur_trigger_ids": scene["blur_boundary_ids"],
        "capture_evidence": scene["capture_evidence"],
        "evidence_sha256": scene["evidence_sha256"],
        "reviews": [],
        "segments": [],
    }
    current = {}
    for revision, (sha, review) in sorted(revisions.items()):
        result = select(root, package, review)
        purpose = result["purpose"]
        entry["reviews"].append(
            {
                "revision": revision,
                "sha256": sha,
                "purpose": purpose,
                "disposition": result["disposition"],
                "blockers": result["blockers"],
            }
        )
        current[purpose] = result
    entry["blur_trigger_ids"] = sorted(
        set(entry["blur_trigger_ids"]).union(
            *(result["blur_trigger_ids"] for result in current.values())
        )
    )
    entry["held_out_ids"] = current.get("triplet", {}).get("selection", {}).get("held_out_ids", [])
    if any(r["disposition"] == "protected_history" for r in entry["reviews"]):
        entry["status"] = "protected_history"
        return entry
    if any(r["disposition"] == "excluded_blur" for r in current.values()):
        entry["status"] = "excluded_blur"
        return entry
    shared_blockers = {
        "history",
        "location",
        "illumination_or_review",
        "season_or_construction_review",
        "pending_observations",
    }
    if any(shared_blockers.intersection(r["blockers"]) for r in current.values()):
        return entry
    for purpose, result in sorted(current.items()):
        metrics = result["metrics"]
        for i in result["eligible_segment_indices"]:
            ids = metrics["segments"][i]
            references = [t for t in metrics["geometric_triplets"] if t["reference"] in ids]
            entry["segments"].append(
                {
                    "purpose": purpose,
                    "stratum": result["stratum"],
                    "index": i,
                    "ids": ids,
                    "triplets": references,
                    **metrics["segment_metrics"][i],
                }
            )
    if entry["segments"]:
        entry["status"] = "eligible"
    return entry


def rebuild(spec_path: Path, output: Path):
    """Validate all sources before atomically replacing a prior catalog."""
    spec_path = spec_path.resolve(strict=True)
    base = spec_path.parent
    output = output.absolute()
    check(not output.is_symlink(), "linked index output")
    output = output.resolve()
    if output.exists():
        check(read(output).get("format") == FORMAT, "output is not a scene index")
    raw_spec = spec_path.read_bytes()
    spec = json.loads(raw_spec, object_pairs_hook=unique_fields)
    check(spec["schema_version"] == 1, "unsupported inventory")
    packages = {}
    inputs = {spec_path: hashlib.sha256(raw_spec).hexdigest()}
    for item in spec["sources"]:
        root = (base / item["root"]).resolve(strict=True)
        check(not output.is_relative_to(root), "index must be outside source")
        legacy = item.get("legacy", False)
        manifest = root / ("info.csv" if legacy else "acquisition-manifest.json")
        identity = digest(manifest)
        check(identity == item["sha256"], "inventory source digest mismatch")
        inputs[manifest] = identity
        release = None if legacy else item["release"]
        pins = {}
        if item.get("pins"):
            path = (base / item["pins"]).resolve(strict=True)
            inputs[path] = digest(path)
            pins = load_capture_pins(path, root)
        if identity not in packages:
            packages[identity] = dict(root=root, release=release, pins=pins, reviews={})
        group = packages[identity]
        check(group["release"] == release and group["pins"] == pins, "conflicting source bindings")
        group["root"] = min(root, group["root"])
        for ref in item.get("reviews", []):
            path = (base / ref["path"]).resolve(strict=True)
            raw = path.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            check(sha == ref["sha256"], "review digest mismatch")
            inputs[path] = sha
            review = json.loads(raw, object_pairs_hook=unique_fields)
            revision = ref["revision"]
            check(type(revision) is int and revision > 0, "invalid review revision")
            history = group["reviews"].setdefault(review["sequence_id"], {})
            check(revision not in history or history[revision][0] == sha, "conflicting review revision")
            history[revision] = (sha, review)

    entries = []
    roots = {}
    for identity, source in sorted(packages.items()):
        root = source["root"]
        roots[identity] = os.path.relpath(root, output.parent)
        if source["release"] is None:
            check(
                not source["reviews"] and not (root / "acquisition-manifest.json").exists(),
                "legacy input requires an unreviewed CSV collection",
            )
            entries.extend(_legacy(root, identity))
            continue
        package = verify_package(root, source["release"], source["pins"])
        check(package["package_sha256"] == identity, "source changed during build")
        for scene in package["scenes"]:
            revisions = source["reviews"].pop(scene["sequence_id"], {})
            entries.append(_entry(root, package, scene, revisions))
        check(not source["reviews"], "review for unknown sequence")

    protected = {
        v["image_sha256"] for e in entries if e["status"] == "protected_history" for v in e["views"]
    }
    excluded_images = {
        v["image_sha256"]
        for e in entries
        for v in e.get("views", [])
        if v["pano_id"] in e["blur_trigger_ids"]
    }
    reserved = {
        v["image_sha256"]
        for e in entries
        for v in e.get("views", [])
        if v["pano_id"] in e["held_out_ids"]
    }
    for entry in entries:
        if entry["status"] != "eligible":
            continue
        hashes = {v["image_sha256"] for v in entry["views"]}
        if hashes & protected:
            entry.update(status="protected_history", segments=[])
        elif hashes & excluded_images:
            entry.update(status="excluded_blur", segments=[])
        elif hashes & reserved:
            held = {v["pano_id"] for v in entry["views"] if v["image_sha256"] in reserved}
            entry["segments"] = [
                segment
                for segment in entry["segments"]
                if not held.intersection(segment["ids"]).difference(
                    entry["held_out_ids"] if segment["purpose"] == "triplet" else ()
                )
            ]
            if not entry["segments"]:
                entry["status"] = "review_required"
    check(output not in inputs, "output overlaps input")
    catalog = {
        "format": FORMAT,
        "selection_version": 2,
        "roots": roots,
        "scenes": entries,
        "inputs": {os.path.relpath(p, output.parent): sha for p, sha in inputs.items()},
    }
    payload = json.dumps(catalog, sort_keys=True, allow_nan=False).encode()
    tmp = tempfile.NamedTemporaryFile(dir=output.parent, delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(payload)
        _check_inputs(output, catalog)
        os.replace(tmp_path, output)
    finally:
        tmp_path.unlink(missing_ok=True)
    return {
        "scenes": len(entries),
        "eligible": sum(e["status"] == "eligible" for e in entries),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _check_inputs(path, catalog):
    for name, expected in catalog["inputs"].items():
        check(digest(path.parent / name) == expected, "catalog input changed, rebuild required")


def _load(path):
    catalog = read(path)
    check(catalog["format"] == FORMAT, "unsupported catalog")
    check(catalog.get("selection_version") == 2, "selection rules changed, rebuild required")
    _check_inputs(path, catalog)
    return catalog


def query(path: Path, *, status="eligible", purpose=None, stratum=None, min_points=0, max_spacing=None):
    path = path.resolve(strict=True)
    catalog = _load(path)
    results = []
    for entry in catalog["scenes"]:
        if status != "all" and entry["status"] != status:
            continue
        segments = [
            s
            for s in entry["segments"]
            if (not purpose or s["purpose"] == purpose)
            and (not stratum or s["stratum"] == stratum)
            and s["point_count"] >= min_points
            and (max_spacing is None or s["max_spacing_m"] <= max_spacing)
        ]
        if not segments and (purpose or stratum or min_points or max_spacing is not None):
            continue
        results.append({**entry, "segments": segments})
    return results


def read_views(path: Path, scene_id: str, purpose: str, segment: int, ids):
    """Return requested PNGs in acquisition order, checking only requested images."""
    path = path.resolve(strict=True)
    catalog = _load(path)
    entry = next((e for e in catalog["scenes"] if e["id"] == scene_id), None)
    check(entry is not None and entry["status"] == "eligible", "scene unavailable")
    selected = next(
        (s for s in entry["segments"] if s["purpose"] == purpose and s["index"] == segment), None
    )
    check(selected is not None and ids and set(ids) <= set(selected["ids"]), "view outside selection")
    root = (path.parent / catalog["roots"][entry["package_sha256"]]).resolve(strict=True)
    result = []
    for view in entry["views"]:
        pid = view["pano_id"]
        if pid in ids:
            image = root / "pano" / (identifier(pid) + ".png")
            check(image.resolve() == image, "linked image")
            data = image.read_bytes()
            check(hashlib.sha256(data).hexdigest() == view["image_sha256"], "image changed")
            result.append((view, data))
    return result
