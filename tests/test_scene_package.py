"""Offline producer contract fixtures. All identities and images are synthetic."""

import csv
import json
import sys

import numpy as np
import pytest
from PIL import Image

from panocrawler.tools.scene_index import query, read_views, rebuild
from panocrawler.tools.scene_package import verify_package
from panocrawler.tools.scene_selection import (
    qualifying_segments,
    route_metrics,
    select,
    write_selection,
)
from panocrawler.tools.scenes import detail_loss, digest, save
from run_acquisition import export_package

RELEASE = "a" * 64


def write_table(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "raw"
    (root / "pano").mkdir(parents=True)
    rows, metadata = [], {}
    for i, pid in enumerate("abc"):
        Image.new("RGB", (1024, 512), (110 + i,) * 3).save(root / "pano" / (pid + ".png"))
        rows.append(
            dict(
                pano_id=pid,
                search_point_id="group",
                step_index=i,
                date="2020-01",
                lat=0,
                lon=i * 0.00005,
            )
        )
        metadata[pid] = dict(
            cached_at=100,
            metadata=dict(
                panoId=pid,
                lat=0,
                lng=i * 0.00005,
                date="2020-01",
                copyright="Photo by: Example",
                reportProblemLink="private",
                session="request-only",
            ),
        )
    save(root / "provider-metadata.json", metadata)
    write_table(root / "info.csv", rows)
    write_table(
        root / "sequence_manifest.csv",
        [dict(sequence_id="group", status="ready", planned_count=3, downloaded_count=3)],
    )
    write_table(
        root / "sequence_edges.csv",
        [
            dict(
                sequence_id="group",
                from_step=i,
                to_step=i + 1,
                from_pano_id=a,
                to_pano_id=b,
                distance_m=5.56,
            )
            for i, (a, b) in enumerate(("ab", "bc"))
        ],
    )
    return root


def pack(dataset, name="job", source=None):
    job = dataset.parent / name
    job.mkdir()
    trusted = {}
    if source:
        path = job / "evidence.json"
        save(path, source)
        trusted["group"] = {"path": path, "sha256": digest(path)}
    export_package(
        dataset,
        job,
        dict(job_id="job", extra="private"),
        dict(release_sha256=RELEASE, runtime={}),
        sources=trusted,
    )
    return job / "dataset", trusted


def fixture_source():
    return dict(
        basis="recorded_capture_session",
        session_id="device-001",
        observations=[
            dict(pano_id=pid, captured_at=f"2020-01-01T00:00:0{i}+00:00", time_precision="second")
            for i, pid in enumerate("abc")
        ],
    )


def test_no_session_or_texture_inference(dataset):
    root, _ = pack(dataset)
    first = verify_package(root, RELEASE)
    assert first == verify_package(root, RELEASE)
    report = first["scenes"][0]
    assert report["capture_status"] == "unknown"
    assert report["capture_evidence"] is None
    assert "possible_large_blur" not in report["flags"]
    assert report["observations"][0]["quality"]["low_texture_tiles"] == 32
    assert "private" not in (root / "provider-metadata.json").read_text()
    assert "private" not in (root / "acquisition-manifest.json").read_text()
    assert "private" in (dataset / "provider-metadata.json").read_text()
    assert report == verify_package(root, RELEASE)["scenes"][0]
    second, _ = pack(dataset, "second")
    assert digest(root / "scenes/group/review-v2.json") == digest(second / "scenes/group/review-v2.json")


def test_session_pin_and_tamper(dataset):
    root, pins = pack(dataset, source=fixture_source())
    scene = verify_package(root, RELEASE, pins)["scenes"][0]
    assert scene["capture_status"] == "verified"
    assert scene["source_pin_verified"] and scene["evaluation_observations"] == ["b"]
    assert not verify_package(root, RELEASE)["scenes"][0]["capture_evidence"]
    (root / "scenes/group/source.json").write_text("{}")
    with pytest.raises(ValueError, match="member changed"):
        verify_package(root, RELEASE, pins)


@pytest.mark.parametrize("fault", ["basis", "order", "group", "job", "month", "precision", "extra"])
def test_reject_false_source(dataset, fault):
    source = fixture_source()
    if fault == "basis":
        source["basis"] = "request_session"
    if fault == "order":
        source["observations"].reverse()
    if fault in ("group", "job"):
        source["session_id"] = fault
    if fault == "month":
        source["observations"][0]["captured_at"] = "2021-02-04T00:00:00Z"
    if fault == "precision":
        source["observations"][0]["time_precision"] = "month"
    if fault == "extra":
        source["link"] = "private"
    with pytest.raises(ValueError):
        pack(dataset, source=source)


def test_duplicate_views_and_wrong_step(dataset):
    (dataset / "pano/b.png").write_bytes((dataset / "pano/a.png").read_bytes())
    root, _ = pack(dataset)
    assert verify_package(root, RELEASE)["scenes"][0]["evaluation_observations"] == []
    path = dataset / "sequence_edges.csv"
    path.write_text(path.read_text().replace("0,1,a,b", "0,2,a,b"))
    with pytest.raises(ValueError, match="edge mismatch"):
        pack(dataset, "bad")


def test_unpinned_source_and_manifest_tamper(dataset):
    root, pins = pack(dataset, source=fixture_source())
    pins["group"]["sha256"] = "0" * 64
    report = verify_package(root, RELEASE, pins)["scenes"][0]
    assert report["capture_status"] == "conflict"
    assert all(p["captured_at"] is None for p in report["observations"])
    assert "capture_source_unverified" in report["flags"]
    path = root / "acquisition-manifest.json"
    original = json.loads(path.read_text())
    original["images"][0]["step_index"] = 2
    save(path, original)
    with pytest.raises(ValueError, match="order"):
        verify_package(root, RELEASE)


def test_legacy_read_only(dataset):
    before = digest(dataset / "info.csv")
    assert verify_package(dataset, RELEASE) == dict(
        status="legacy_review_required", groups=1, observations=3
    )
    assert digest(dataset / "info.csv") == before


def test_reciprocal_links_allow_only_inference(dataset):
    path = dataset / "provider-metadata.json"
    cache = json.loads(path.read_text())
    for pid in cache:
        cache[pid]["metadata"]["links"] = [{"panoId": other} for other in cache if other != pid]
    save(path, cache)
    root, _ = pack(dataset)
    report = verify_package(root, RELEASE)["scenes"][0]
    assert report["schema_version"] == 2
    assert report["capture_status"] == "inferred"
    assert report["capture_evidence"] is None


def test_prior_review_replay(dataset):
    from panocrawler.tools.scene_package import build_reviews

    root, _ = pack(dataset)
    path = root / "acquisition-manifest.json"
    manifest = json.loads(path.read_text())
    manifest["scene_schema_version"] = 1
    (root / "scenes/group/review-v2.json").unlink()
    build_reviews(root, manifest, {}, writing=True)
    item = next(f for f in manifest["files"] if f["path"].endswith("review-v2.json"))
    prior = root / "scenes/group/review-v1.json"
    item.update(path="scenes/group/review-v1.json", sha256=digest(prior), bytes=prior.stat().st_size)
    save(path, manifest)
    assert verify_package(root, RELEASE)["scenes"][0]["schema_version"] == 1


def test_external_pin_cli(dataset, monkeypatch, capsys):
    from run_acquisition import main

    root, pins = pack(dataset, source=fixture_source())
    pin_file = dataset.parent / "pins.json"
    record = {"capture_sources": {"group": {"sha256": pins["group"]["sha256"]}}}
    save(pin_file, record)
    args = [
        "run_acquisition.py",
        "--verify-package",
        str(root),
        "--expected-release",
        RELEASE,
        "--capture-pins",
    ]
    monkeypatch.setattr(sys, "argv", [*args, str(pin_file)])
    main()
    scene = json.loads(capsys.readouterr().out)["scenes"][0]
    assert scene["capture_status"] == "verified"
    save(pin_file, {"capture_sources": {"group": {"sha256": "invalid"}}})
    with pytest.raises(ValueError, match="digest"):
        main()
    monkeypatch.setattr(sys, "argv", [*args, str(root / "acquisition-manifest.json")])
    with pytest.raises(ValueError, match="external"):
        main()


def test_gap_breaks_route_without_renumbering():
    scene = {
        "ordered_observation_ids": list("abcdefg"),
        "observations": [{"coordinates": (0, i * 0.00005)} for i in range(7)],
        "adjacency": [{"distance_m": 5.56} for _ in range(6)],
    }
    stats = route_metrics(scene, set("abcefg"), set(range(6)), set("bf"), 0.1)
    assert stats["segments"] == [list("abc"), list("efg")]
    assert stats["longest_segment_count"] == 3
    assert qualifying_segments(stats, {"min_triplets": 2}) == []
    assert qualifying_segments(stats, {"min_contiguous_points": 4}) == []
    assert qualifying_segments(stats, {"min_segment_length_m": 12}) == []
    assert qualifying_segments(stats, {"min_segment_length_m": 11}) == [0, 1]
    assert stats["max_gap_m"] == pytest.approx(11.12)
    assert stats["route_coverage"] == pytest.approx(4 / 6)
    assert [t["reference"] for t in stats["geometric_triplets"]] == ["b", "f"]
    assert not route_metrics(scene, set("abc"), {0}, {"b"}, 0.1)["geometric_triplets"]
    assert not route_metrics(scene, set("abc"), {0, 1}, {"b", "c"}, 0.1)["geometric_triplets"]


def test_selection_keeps_evidence_and_protects_history(dataset, tmp_path):
    metadata = dataset / "provider-metadata.json"
    cache = json.loads(metadata.read_text())
    for pid in cache:
        cache[pid]["metadata"]["links"] = [{"panoId": other} for other in cache if other != pid]
    save(metadata, cache)
    root, pins = pack(dataset, source=fixture_source())
    package = verify_package(root, RELEASE, pins)
    review = dict(
        schema_version=1,
        sequence_id="group",
        expected_release=RELEASE,
        package_sha256=package["package_sha256"],
        ordered_observation_ids=list("abc"),
        historical_use="none_found",
        historical_review_basis="fixture",
        spatial_review=dict(
            status="confirmed_nearby", changes="consistent", reviewer="test", basis="fixture"
        ),
        quality_review=dict(
            reviewer="test",
            basis="fixture",
            illumination="consistent",
            observations=dict.fromkeys("abc", "low_texture"),
        ),
        selection=dict(held_out_ids=["b"], max_cross_track_m=0.1),
    )
    assert select(root, package, review)["eligible_triplet_count"] == 1
    assert select(root, verify_package(root, RELEASE), review)["eligible_triplet_count"] == 0
    route = dict(review, selection={"purpose": "route", "min_contiguous_points": 3})
    result = select(root, package, route)
    assert result["eligible_segment_indices"] == [0]
    assert result["eligible_triplet_count"] == 0
    assert result["disposition"] == "scene_candidate"
    route["selection"]["min_contiguous_points"] = 4
    assert select(root, package, route)["disposition"] == "hold"
    route["selection"]["held_out_ids"] = ["b"]
    with pytest.raises(ValueError, match="held-out"):
        select(root, package, route)
    review["selection"]["max_spacing_m"] = 4
    assert select(root, package, review)["metrics"]["longest_segment_count"] == 1
    del review["selection"]["max_spacing_m"]
    quality = review["quality_review"]
    quality["observations"]["b"] = "large_blur"
    result = select(root, package, review)
    assert result["disposition"] == "excluded_blur"
    assert result["blur_trigger_ids"] == ["b"]
    assert result["metrics"] is None
    assert all(p["action"] == "exclude_scene" for p in result["observations"])
    assert result["eligible_triplet_count"] == 0
    quality["observations"]["b"] = "capture_defect"
    assert select(root, package, review)["observations"][1]["action"] == "system_limitation"
    review["frozen"] = True
    assert select(root, package, review)["disposition"] == "protected_history"
    review.update(frozen=False, historical_use="used")
    source = tmp_path / "review.json"
    output = tmp_path / "selection-0001.json"
    save(source, review)
    assert write_selection(root, package, source, output)["metrics"] is None
    with pytest.raises(FileExistsError):
        write_selection(root, package, source, output)
    with pytest.raises(ValueError, match="outside"):
        write_selection(root, package, source, root / "selection.json")
    assert verify_package(root, RELEASE, pins) == package


def test_detail_loss_requires_a_broad_transition_and_handles_the_seam():
    pixels = np.full((512, 1024), 100.0)
    assert not detail_loss(pixels)["possible_detail_loss"]
    pixels[:, ::2] = 112
    pixels[352:, :128] = 100
    pixels[352:, -128:] = 100
    assert detail_loss(pixels)["longest_run"] == 8
    assert detail_loss(pixels)["possible_detail_loss"]
    pixels[352:, 90:94] = 180
    assert not detail_loss(pixels)["possible_detail_loss"]


def test_boundary_localizes_late_loss_across_seam():
    pixels = np.full((512, 1024), 100.0)
    pixels[:, ::2] = 112
    pixels[432:, :128] = 100
    pixels[432:, -128:] = 100
    report = detail_loss(pixels)
    assert not report["possible_detail_loss"]
    boundary = report["boundary"]
    assert boundary["possible_blur_boundary"]
    assert boundary["coherent_columns"] == 8
    assert boundary["onset_y_by_column"] == [432] * 4 + [None] * 24 + [432] * 4
    pixels[432:, 90:94] = 180
    assert not detail_loss(pixels)["boundary"]["possible_blur_boundary"]


def test_boundary_requires_consistent_height_and_texture():
    pixels = np.full((512, 1024), 100.0)
    assert not detail_loss(pixels)["boundary"]["possible_blur_boundary"]
    pixels[:, ::2] = 112
    pixels[336:, :128] = 100
    pixels[416:, 128:256] = 100
    assert detail_loss(pixels)["boundary"]["coherent_columns"] == 4


def test_one_boundary_excludes_the_whole_scene(dataset):
    pixels = np.full((512, 1024), 100, dtype=np.uint8)
    pixels[:352, ::2] = 140
    Image.fromarray(pixels).save(dataset / "pano/b.png")
    root, pins = pack(dataset, source=fixture_source())
    package = verify_package(root, RELEASE, pins)
    assert package["blur_exclusions"] == {"group": ["b"]}
    assert (
        json.loads((root / "acquisition-manifest.json").read_text())["blur_exclusions"]
        == package["blur_exclusions"]
    )
    scene = package["scenes"][0]
    assert scene["status"] == "excluded_blur"
    review = dict(scene, schema_version=1, historical_use="none_found", selection={"purpose": "route"})
    review["quality_review"]["observations"] = dict.fromkeys("abc", "clear")
    result = select(root, package, review)
    assert result["disposition"] == "excluded_blur"
    assert result["eligible_segment_indices"] == []
    assert result["metrics"] is None
    assert len(result["observations"]) == 3
    review["frozen"] = True
    assert select(root, package, review)["disposition"] == "protected_history"


@pytest.fixture
def catalog_inputs(dataset, tmp_path):
    metadata = dataset / "provider-metadata.json"
    cache = json.loads(metadata.read_text())
    for pid in cache:
        cache[pid]["metadata"]["links"] = [{"panoId": other} for other in cache if other != pid]
    save(metadata, cache)
    root, pins = pack(dataset, source=fixture_source())
    sha = digest(root / "acquisition-manifest.json")
    save(tmp_path / "pins.json", {"capture_sources": {"group": {"sha256": pins["group"]["sha256"]}}})
    review = dict(
        schema_version=1,
        sequence_id="group",
        expected_release=RELEASE,
        package_sha256=sha,
        ordered_observation_ids=list("abc"),
        historical_use="none_found",
        historical_review_basis="fixture",
        spatial_review=dict(
            status="confirmed_nearby", changes="consistent", reviewer="test", basis="fixture"
        ),
        quality_review=dict(
            reviewer="test",
            basis="fixture",
            illumination="consistent",
            observations=dict.fromkeys("abc", "low_texture"),
        ),
        selection=dict(held_out_ids=["b"], max_cross_track_m=0.1),
    )
    first = tmp_path / "first.json"
    save(first, review)
    source = dict(
        root="job/dataset",
        sha256=sha,
        release=RELEASE,
        pins="pins.json",
        reviews=[dict(path=first.name, sha256=digest(first), revision=1)],
    )
    spec = tmp_path / "inventory.json"
    save(spec, {"schema_version": 1, "sources": [source, source]})
    return root, spec, tmp_path / "index.json", source, review


def test_catalog_rebuild_and_on_demand(catalog_inputs):
    root, spec, index, source, review = catalog_inputs
    first = rebuild(spec, index)
    assert first["eligible"] == first["scenes"] == 1
    assert rebuild(spec, index) == first
    (entry,) = query(index, purpose="triplet", stratum="standard", min_points=3, max_spacing=6)
    assert not query(index, purpose="route")
    assert not query(index, max_spacing=5)
    assert not query(index, stratum="difficult")
    assert not query(index, min_points=4)
    assert entry["segments"][0]["triplets"][0]["reference"] == "b"
    assert not list(index.parent.glob("*.png"))
    (root / "pano/b.png").unlink()
    views = read_views(index, entry["id"], "triplet", 0, ["c", "a", "a"])
    assert [v["pano_id"] for v, data in views] == ["a", "c"]
    with pytest.raises(FileNotFoundError):
        read_views(index, entry["id"], "triplet", 0, ["b"])
    (root / "pano/a.png").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="changed"):
        read_views(index, entry["id"], "triplet", 0, ["a"])
    with pytest.raises(ValueError):
        rebuild(spec, index)
    assert digest(index) == first["sha256"]


@pytest.mark.parametrize(
    "reason,expected",
    [("used", "protected_history"), ("large_blur", "excluded_blur"), ("unknown", "review_required")],
)
def test_catalog_review_revisions(catalog_inputs, reason, expected):
    root, spec, index, source, review = catalog_inputs
    rebuild(spec, index)
    if reason == "large_blur":
        review["quality_review"]["observations"]["b"] = reason
    else:
        review["historical_use"] = reason
    revision = spec.parent / "second.json"
    save(revision, review)
    source["reviews"].insert(0, dict(path=revision.name, sha256=digest(revision), revision=2))
    save(spec, {"schema_version": 1, "sources": [source]})
    with pytest.raises(ValueError, match="rebuild"):
        query(index)
    rebuild(spec, index)
    assert query(index) == []
    (item,) = query(index, status=expected)
    assert len(item["reviews"]) == 2
    with pytest.raises(ValueError, match="unavailable"):
        read_views(index, item["id"], "triplet", 0, ["a"])


def test_catalog_missing_pin_legacy_and_cli(catalog_inputs, capsys):
    from panocrawler.cli import main

    root, spec, index, source, review = catalog_inputs
    del source["pins"]
    legacy = dict(root="raw", legacy=True, sha256=digest(spec.parent / "raw/info.csv"))
    save(spec, {"schema_version": 1, "sources": [legacy, source]})
    assert main(["scenes", "build", str(spec), "--index", str(index)]) == 0
    assert json.loads(capsys.readouterr().out)["eligible"] == 0
    assert main(["scenes", "query", "--index", str(index), "--status", "all"]) == 0
    assert {e["status"] for e in json.loads(capsys.readouterr().out)} == {
        "review_required",
        "legacy_review_required",
    }


def test_shared_images_keep_distinct_provenance_and_protection(catalog_inputs, dataset):
    root, spec, index, source, review = catalog_inputs
    other, _ = pack(dataset, "other", fixture_source())
    second = dict(source, root="other/dataset", sha256=digest(other / "acquisition-manifest.json"))
    revised = spec.parent / "protected.json"
    save(revised, dict(review, package_sha256=second["sha256"], frozen=True))
    second["reviews"] = [dict(path=revised.name, sha256=digest(revised), revision=1)]
    save(spec, dict(schema_version=1, sources=[source, second]))
    assert rebuild(spec, index)["scenes"] == 2
    assert len(query(index, status="protected_history")) == 2
    assert query(index) == []


def test_catalog_rejects_conflicting_revision(catalog_inputs):
    _, spec, index, source, review = catalog_inputs
    previous = rebuild(spec, index)
    changed = spec.parent / "conflict.json"
    save(changed, dict(review, frozen=True))
    source["reviews"].append(dict(path=changed.name, sha256=digest(changed), revision=1))
    save(spec, dict(schema_version=1, sources=[source]))
    with pytest.raises(ValueError, match="conflicting review"):
        rebuild(spec, index)
    assert digest(index) == previous["sha256"]


def test_catalog_cross_purpose_review_and_holdout(catalog_inputs):
    _, spec, index, source, review = catalog_inputs
    route = spec.parent / "route.json"
    save(route, dict(review, selection={"purpose": "route"}))
    source["reviews"].append(dict(path=route.name, sha256=digest(route), revision=2))
    save(spec, dict(schema_version=1, sources=[source]))
    rebuild(spec, index)
    (entry,) = query(index, purpose="triplet")
    assert query(index, purpose="route") == []
    with pytest.raises(ValueError, match="outside selection"):
        read_views(index, entry["id"], "route", 0, ["b"])

    pending = spec.parent / "pending.json"
    save(pending, dict(review, historical_use="unknown", selection={"purpose": "route"}))
    source["reviews"].append(dict(path=pending.name, sha256=digest(pending), revision=3))
    save(spec, dict(schema_version=1, sources=[source]))
    rebuild(spec, index)
    assert query(index) == []
    with pytest.raises(ValueError, match="unavailable"):
        read_views(index, entry["id"], "triplet", 0, ["b"])


def test_shared_holdout_cannot_be_reused_as_route(catalog_inputs, dataset):
    _, spec, index, source, review = catalog_inputs
    other, _ = pack(dataset, "other", fixture_source())
    second = dict(source, root="other/dataset", sha256=digest(other / "acquisition-manifest.json"))
    revision = spec.parent / "other-route.json"
    save(revision, dict(review, package_sha256=second["sha256"], selection={"purpose": "route"}))
    second["reviews"] = [dict(path=revision.name, sha256=digest(revision), revision=1)]
    save(spec, dict(schema_version=1, sources=[source, second]))
    rebuild(spec, index)
    assert len(query(index, purpose="triplet")) == 1
    assert query(index, purpose="route") == []
    assert len(query(index, status="all")) == 2
