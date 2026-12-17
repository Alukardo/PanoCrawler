"""Acquisition package export and read-only verification."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .scenes import (
    capture_record,
    check,
    digest,
    identifier,
    public_metadata,
    review,
    save,
    table,
)


def unique_fields(pairs):
    fields = dict(pairs)
    check(len(fields) == len(pairs), "duplicate evidence field")
    return fields


def read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)


def load_capture_pins(path: Path, package: Path, *, service_config=False):
    """Only trust a separately supplied digest list outside the inspected package."""
    check(not path.resolve().is_relative_to(package.resolve()), "capture pins must be external")
    document = read(path)
    check(isinstance(document, dict), "invalid pin file")
    sources = document.get("capture_sources", {} if service_config else None)
    check(isinstance(sources, dict), "capture_sources must be a mapping")
    for sid, item in sources.items():
        identifier(sid)
        check(
            isinstance(item, dict)
            and isinstance(item.get("sha256"), str)
            and re.fullmatch("[0-9a-f]{64}", item["sha256"]),
            "invalid capture source digest",
        )
    return sources


def capture_status(report, source_hash, expected_hash):
    """Classify continuity separately from package integrity and research eligibility."""
    if source_hash:
        if expected_hash is None:
            return "unknown"
        return "verified" if source_hash == expected_hash else "conflict"
    if expected_hash:
        return "unknown"
    dates = {o["provider_date"] for o in report["observations"]}
    if len(dates - {None}) > 1:
        return "conflict"
    gaps = {"missing_provider_metadata", "duplicate_view", "spacing_review", "adjacency_review"}
    if None in dates or gaps.intersection(report["flags"]):
        return "unknown"
    return "inferred"


def build_reviews(root, manifest, trusted, *, writing=False):
    version = manifest.get("scene_schema_version", 2)
    sequences = table(root / "sequence_manifest.csv")
    ready = sorted(s["sequence_id"] for s in sequences if s["status"] == "ready")
    check(
        ready and ready == sorted(manifest["ready_sequence_ids"]) and len(set(ready)) == len(ready),
        "ready set mismatch",
    )
    rows = [r for r in table(root / "info.csv") if r["search_point_id"] in ready]
    images = {x["pano_id"]: x for x in manifest["images"]}
    check(
        len(rows) == manifest["image_count"] == len(images) == len(manifest["images"])
        and set(images) == {r["pano_id"] for r in rows},
        "image set mismatch",
    )
    cache_path = root / "provider-metadata.json"
    cache = read(cache_path) if cache_path.exists() else {}
    edges = table(root / "sequence_edges.csv")
    check(sum(e["sequence_id"] in ready for e in edges) == manifest["edge_count"], "edge count")
    results = []
    sessions = set()
    for sid in ready:
        identifier(sid)
        ordered = sorted(
            (r for r in rows if r["search_point_id"] == sid), key=lambda r: int(r["step_index"])
        )
        (group,) = [s for s in sequences if s["sequence_id"] == sid]
        check(
            int(group["planned_count"]) == int(group["downloaded_count"]) == len(ordered),
            "incomplete group",
        )
        folder = root / "scenes" / sid
        origin = folder / "source.json"
        record = folder / "capture-session.json"
        source = None
        if writing and sid in trusted:
            spec = trusted[sid]
            raw = Path(spec["path"]).read_bytes()
            check(hashlib.sha256(raw).hexdigest() == spec["sha256"], "untrusted capture source")
            source = json.loads(raw, object_pairs_hook=unique_fields)
            check(not re.search(rb"[/\\?=]|AIza[\w-]{35}", raw), "non-public source")
            evidence = capture_record(source, sid, ordered)
            save(record, evidence)
            origin.write_bytes(raw)
        elif record.exists() or origin.exists():
            source = read(origin)
            check(read(record) == capture_record(source, sid, ordered), "capture evidence conflict")
        if source:
            check(
                source["session_id"] != manifest["request"].get("job_id"), "job is not a capture session"
            )
            sessions.add(record)
        report = review(
            root,
            sid,
            ordered,
            [e for e in edges if e["sequence_id"] == sid],
            images,
            cache,
            source,
            version,
            screen=True,
        )
        # Runtime hints are separate from the archived v1/v2 review contract.
        hints = {p["pano_id"]: p["quality"].pop("detail_loss") for p in report["observations"]}
        report["evidence_sha256"] = {
            p.relative_to(root).as_posix(): digest(p)
            for p in (
                cache_path,
                root / "info.csv",
                root / "sequence_edges.csv",
                root / "sequence_manifest.csv",
                origin,
                record,
            )
            if p.exists()
        }
        target = folder / f"review-v{version}.json"
        if writing:
            save(target, report)
        elif manifest.get("scene_schema_version") or target.exists():
            check(read(target) == json.loads(json.dumps(report)), "scene review mismatch")
        report["detail_loss_screen"] = hints
        report["blur_boundary_ids"] = [
            pid for pid, hint in hints.items() if hint["boundary"]["possible_blur_boundary"]
        ]
        report["status"] = "excluded_blur" if report["blur_boundary_ids"] else "review_required"
        expected = trusted.get(sid, {}).get("sha256")
        source_hash = report["evidence_sha256"].get(f"scenes/{sid}/source.json")
        report["capture_status"] = capture_status(report, source_hash, expected)
        if source:
            report["source_pin_verified"] = report["capture_status"] == "verified"
            if not report["source_pin_verified"]:
                report["capture_evidence"] = None
                report["flags"].append("capture_source_unverified")
                for point in report["observations"]:
                    point.update(captured_at=None, time_precision="unknown")
        if report["capture_status"] == "conflict":
            report["flags"].append("capture_evidence_conflict")
        results.append(report)
    check(set(root.rglob("capture-session.json")) == sessions, "unbound session")
    return results


def blur_exclusions(reports):
    return {r["sequence_id"]: r["blur_boundary_ids"] for r in reports if r["blur_boundary_ids"]}


def verify_package(root, expected_release, trusted=None):
    root = Path(root).resolve(strict=True)
    path = root / "acquisition-manifest.json"
    if not path.exists():
        check(not path.is_symlink() and not (root / "scenes").exists(), "missing package manifest")
        rows = table(root / "info.csv")
        return dict(
            status="legacy_review_required",
            observations=len(rows),
            groups=len({r["search_point_id"] for r in rows if r.get("search_point_id")}),
        )
    check(not path.is_symlink(), "linked manifest")
    manifest = read(path)
    check(
        manifest["producer"] == "PanoCrawler"
        and manifest["schema_version"] == 1
        and re.fullmatch("[0-9a-f]{64}", expected_release)
        and manifest["producer_release_sha256"] == expected_release,
        "producer mismatch",
    )
    check(manifest.get("scene_schema_version", 1) in (1, 2), "unsupported scene schema")
    indexed = {}
    for item in manifest["files"]:
        name = item["path"]
        member = root / name
        check(
            not Path(name).is_absolute()
            and member.resolve() == member
            and member.is_relative_to(root)
            and member.relative_to(root).as_posix() == name
            and name not in indexed
            and member.is_file()
            and member.stat().st_size == item["bytes"]
            and digest(member) == item["sha256"],
            "package member changed",
        )
        indexed[name] = item
    check(not any(p.is_symlink() for p in root.rglob("*")), "linked package content")
    check(
        {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p != path}
        == set(indexed),
        "unbound member",
    )
    for image in manifest["images"]:
        item = indexed[image["path"]]
        check(item["sha256"] == image["sha256"] and item["bytes"] == image["bytes"], "image mismatch")
    reports = build_reviews(root, manifest, trusted or {})
    exclusions = blur_exclusions(reports)
    if "blur_exclusions" in manifest:
        check(manifest["blur_exclusions"] == exclusions, "scene blur decision mismatch")
    identity = digest(path)
    for report in reports:
        report.update(
            package_sha256=identity,
            expected_release=expected_release,
            scene_id=identity + "/" + report["sequence_id"],
        )
    return dict(
        status="integrity_verified",
        package_sha256=identity,
        members=len(indexed),
        scenes=reports,
        blur_exclusions=exclusions,
        expected_release=expected_release,
    )


def project_provider(cache_path, root, images):
    if cache_path.exists():
        save(
            root / "provider-metadata.json",
            public_metadata(read(cache_path), [image["pano_id"] for image in images]),
        )
