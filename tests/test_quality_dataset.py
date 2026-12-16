from __future__ import annotations

from types import SimpleNamespace

from PIL import Image

from panorama.panorama_transform import PanoramaTransformer, apply_heading_adjustment
from panorama.search import Panorama
from panocrawler.tools import quality_dataset


def test_select_diverse_candidates_prefers_distinct_years():
    candidates = [
        quality_dataset.Candidate(
            "a", 1.0, 2.0, Panorama(pano_id="p1", lat=1, lon=2, heading=0, date="2020-01")
        ),
        quality_dataset.Candidate(
            "a", 1.0, 2.0, Panorama(pano_id="p2", lat=1, lon=2, heading=0, date="2021-01")
        ),
        quality_dataset.Candidate(
            "a", 1.0, 2.0, Panorama(pano_id="p3", lat=1, lon=2, heading=0, date="2020-02")
        ),
    ]
    selected = quality_dataset.select_diverse_candidates(candidates, sample_count=2)
    assert {candidate.year for candidate in selected} == {"2020", "2021"}


def test_write_dataset_records_quality_metrics_without_network(tmp_path, monkeypatch):
    pano = Panorama(pano_id="p1", lat=1.0, lon=2.0, heading=180.0, date="2020-01")
    candidate = quality_dataset.Candidate("test_city", 1.1, 2.2, pano)
    args = SimpleNamespace(
        output_dir=str(tmp_path / "quality_dataset"),
        zoom=1,
        delay=0.0,
        max_bottom_black_ratio=0.01,
        min_sharpness_ratio=0.0,
        max_heading_diff=0.0,
    )
    raw = Image.new("RGB", (4, 2), color=(255, 255, 255))
    base = Image.new("RGB", (4, 2))
    for x in range(4):
        for y in range(2):
            base.putpixel((x, y), (x * 50, y * 50, 100))
    final = apply_heading_adjustment(base, pano.heading)
    stages = SimpleNamespace(raw=raw, base=base, final=final, zoom=1, downloaded_tiles=1)

    monkeypatch.setattr(quality_dataset, "get_session", lambda: object())
    monkeypatch.setattr(quality_dataset, "get_panorama_stages", lambda **_kwargs: stages)
    monkeypatch.setattr(quality_dataset.time, "sleep", lambda _delay: None)
    monkeypatch.setattr(
        "panorama.quality.get_panorama_transformer",
        lambda: PanoramaTransformer(orientation_mode="heading"),
    )

    rows = quality_dataset.write_dataset(args, [candidate])
    assert rows[0]["status"] == "ok"
    assert rows[0]["quality_pass"] is True
    assert rows[0]["orientation_mode"] == "heading"
    assert rows[0]["orientation_mean_abs_diff"] == 0.0
    assert rows[0]["heading_mean_abs_diff"] == 0.0
    assert (tmp_path / "quality_dataset" / "raw" / "2020_p1.png").exists()
    assert (tmp_path / "quality_dataset" / "base" / "2020_p1.png").exists()
    assert (tmp_path / "quality_dataset" / "final" / "2020_p1.png").exists()
    assert (tmp_path / "quality_dataset" / "manifest.csv").exists()
    assert (tmp_path / "quality_dataset" / "metrics.jsonl").exists()
