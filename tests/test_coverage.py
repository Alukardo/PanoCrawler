from __future__ import annotations

from panocrawler.core.coverage import CoverageRegion, CoverageTracker


def regions():
    return [
        CoverageRegion("north", (0.0, 0.001, 0.0, 0.001)),
        CoverageRegion("south", (-0.001, 0.0, 0.0, 0.001)),
    ]


def test_grid_cells_do_not_repeat_and_regions_advance_evenly(tmp_path):
    tracker = CoverageTracker(tmp_path / "coverage.json", regions(), spacing_meters=50)
    first = tracker.next_cells(6)
    assert len({(cell.region_id, cell.index) for cell in first}) == 6
    assert {region_id: sum(cell.region_id == region_id for cell in first) for region_id in ("north", "south")} == {
        "north": 3,
        "south": 3,
    }
    for cell in first:
        tracker.record(cell, "no_panorama")
    second = tracker.next_cells(6)
    assert not {(cell.region_id, cell.index) for cell in first} & {
        (cell.region_id, cell.index) for cell in second
    }


def test_pending_cells_are_retried_after_restart(tmp_path):
    path = tmp_path / "coverage.json"
    tracker = CoverageTracker(path, regions(), spacing_meters=50)
    pending = tracker.next_cells(4)
    restored = CoverageTracker(path, regions(), spacing_meters=50)
    assert restored.next_cells(4) == pending

    restored.record(pending[0], "created", "p1")
    restarted = CoverageTracker(path, regions(), spacing_meters=50)
    next_batch = restarted.next_cells(4)
    assert pending[0] not in next_batch
    assert next_batch[:3] == pending[1:]


def test_snapshot_reports_coverage_duplicates_and_saturation_signal(tmp_path):
    tracker = CoverageTracker(tmp_path / "coverage.json", regions(), spacing_meters=50)
    cells = tracker.next_cells(3)
    tracker.record(cells[0], "created", "p1")
    tracker.record(cells[1], "duplicate_pano", "p1")
    tracker.record(cells[2], "no_panorama")
    snapshot = tracker.snapshot()
    assert snapshot["completed_cells"] == 3
    assert snapshot["pending_cells"] == 0
    assert snapshot["duplicate_hit_ratio"] == 0.5
    assert snapshot["consecutive_no_new"] == 2
    assert snapshot["coverage_ratio"] > 0


def test_region_definition_change_requires_explicit_state_reset(tmp_path):
    path = tmp_path / "coverage.json"
    CoverageTracker(path, regions(), spacing_meters=50).next_cells(1)
    changed = [CoverageRegion("north", (0.0, 0.002, 0.0, 0.001)), regions()[1]]
    try:
        CoverageTracker(path, changed, spacing_meters=50)
    except ValueError as exc:
        assert "coverage region changed" in str(exc)
    else:
        raise AssertionError("changed coverage region must not silently reuse old state")


def test_region_set_change_requires_explicit_state_reset(tmp_path):
    path = tmp_path / "coverage.json"
    CoverageTracker(path, regions(), spacing_meters=50).next_cells(1)

    try:
        CoverageTracker(path, regions()[:1], spacing_meters=50)
    except ValueError as exc:
        assert "region set changed" in str(exc)
    else:
        raise AssertionError("changed coverage region set must not reuse old state")


def test_duplicate_region_ids_are_rejected(tmp_path):
    duplicate_regions = [regions()[0], CoverageRegion("north", (-1.0, 0.0, 0.0, 1.0))]

    try:
        CoverageTracker(tmp_path / "coverage.json", duplicate_regions, spacing_meters=50)
    except ValueError as exc:
        assert "must be unique" in str(exc)
    else:
        raise AssertionError("duplicate coverage region IDs must be rejected")
