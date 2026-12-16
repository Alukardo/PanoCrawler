from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from panorama.download import Tile, choose_best_zoom_for_output
from panorama.official_streetview import StreetViewLink, StreetViewMetadata
from panorama.search import Panorama
from panorama.sequence_graph import VerifiedSequence
from panocrawler.cli import _download_command, main as cli_main
from panocrawler.application import create_application
from panocrawler.core.models import DownloadResult, DownloadStatus
from panocrawler.core.storage import MetadataRepository
from panocrawler.pipeline.base import FunctionStage, Pipeline, StageDefinition
from panocrawler.pipeline.contexts import SequenceContext
from panocrawler.pipeline.download import DownloadPipeline, create_download_context
from panocrawler.pipeline.sequence import SequenceCrawlRunner, SequencePipeline, _download_members


def metadata(pano_id: str = "p1") -> StreetViewMetadata:
    return StreetViewMetadata(
        pano_id=pano_id,
        lat=1.0,
        lon=2.0,
        heading=90.0,
        tilt=90.0,
        roll=0.0,
        date="2025-01",
        image_width=1024,
        image_height=512,
        tile_width=512,
        tile_height=512,
        links=(),
    )


class FakeClient:
    def __init__(self, item: StreetViewMetadata):
        self.item = item

    def find_pano_ids(self, _locations, radius=50):
        return [self.item.pano_id]

    def get_metadata(self, _pano_id):
        return self.item


def repository(tmp_path: Path) -> MetadataRepository:
    value = MetadataRepository(tmp_path / "pano", tmp_path / "info.csv")
    value.initialize()
    return value


def config() -> dict:
    return {
        "output_size": [4, 2],
        "black_threshold": 15,
        "panorama_orientation_mode": "none",
        "streetview_search_radius": 50,
    }


def test_pipeline_runs_in_order_and_stops_after_failure():
    calls = []

    def first(_context):
        calls.append("first")

    def fail(_context):
        calls.append("fail")
        raise RuntimeError("stop here")

    def never(_context):
        calls.append("never")

    pipeline = Pipeline(
        "ExamplePipeline",
        "example/v1",
        [
            FunctionStage(StageDefinition("EX-01", "first", "First"), first),
            FunctionStage(StageDefinition("EX-02", "fail", "Fail"), fail),
            FunctionStage(StageDefinition("EX-03", "never", "Never"), never),
        ],
    )
    report = pipeline.run(object())
    assert calls == ["first", "fail"]
    assert not report.success
    assert report.failed_stage_id == "EX-02"
    assert [item.stage_id for item in report.completed] == ["EX-01"]


def test_download_and_sequence_stage_numbers_are_stable():
    assert DownloadPipeline().stage_ids == tuple(f"DL-{index:02d}" for index in range(1, 12))
    assert SequencePipeline().stage_ids == tuple(f"SQ-{index:02d}" for index in range(1, 15))


def test_official_metadata_infers_lower_resolution_photo_sphere_zoom():
    item = StreetViewMetadata(
        **{
            **metadata("photo-sphere").__dict__,
            "image_width": 5376,
            "image_height": 2688,
        }
    )

    panorama = Panorama.from_official_metadata(item)

    assert panorama.max_zoom == 4
    assert choose_best_zoom_for_output(panorama, (1024, 512)) == 2
    assert panorama.get_canvas_size(2) == (1344, 672)


def test_download_pipeline_logs_numbered_stage(monkeypatch, tmp_path, caplog):
    item = metadata()
    repo = repository(tmp_path)
    repo.persist_image(item.pano_id, Image.new("RGB", (4, 2)))
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    caplog.set_level(logging.INFO)
    result = DownloadPipeline().run(
        create_download_context(
            config=config(),
            repository=repo,
            client=FakeClient(item),
            session=object(),
            pano_id=item.pano_id,
        )
    )
    assert result.status == DownloadStatus.METADATA_REPAIRED
    assert repo.has_metadata(item.pano_id)
    assert "DownloadPipeline DL-03/11 fetch_metadata" in caplog.text


def test_download_pipeline_creates_image_and_metadata(monkeypatch, tmp_path):
    item = metadata()
    constructor = {}

    class FakeDownloader:
        def __init__(self, _api_key, **kwargs):
            constructor.update(kwargs)

        def iter_tiles(self, *_args, **_kwargs):
            yield Tile(0, 0, Image.new("RGB", (512, 512), "white"))

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr("panocrawler.pipeline.download.MapsTileAPIDownloader", FakeDownloader)
    repo = repository(tmp_path)
    result = DownloadPipeline().run(
        create_download_context(
            config={**config(), "tile_timeout": 7, "max_retries": 5},
            repository=repo,
            client=FakeClient(item),
            session=object(),
            location=(1.0, 2.0),
        )
    )
    assert result.status == DownloadStatus.CREATED
    assert result.downloaded_tiles == 1
    assert constructor["timeout"] == 7
    assert constructor["max_retries"] == 5
    assert constructor["client"].item is item
    assert repo.image_exists(item.pano_id)
    assert repo.has_metadata(item.pano_id)


def test_download_pipeline_reports_image_saved_metadata_failure(monkeypatch, tmp_path):
    item = metadata()

    class FailingRepository(MetadataRepository):
        def upsert_metadata(self, record):
            raise OSError("csv unavailable")

    class FakeDownloader:
        def __init__(self, _api_key, **_kwargs):
            pass

        def iter_tiles(self, *_args, **_kwargs):
            yield Tile(0, 0, Image.new("RGB", (512, 512), "white"))

    repo = FailingRepository(tmp_path / "pano", tmp_path / "info.csv")
    repo.initialize()
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr("panocrawler.pipeline.download.MapsTileAPIDownloader", FakeDownloader)
    result = DownloadPipeline().run(
        create_download_context(
            config=config(),
            repository=repo,
            client=FakeClient(item),
            session=object(),
            pano_id=item.pano_id,
        )
    )
    assert result.status == DownloadStatus.IMAGE_SAVED_METADATA_FAILED
    assert result.failed_stage_id == "DL-11"
    assert repo.image_exists(item.pano_id)


def test_metadata_repository_preserves_opaque_extension_fields(tmp_path):
    repo = repository(tmp_path)
    item = Panorama.from_official_metadata(metadata())
    repo.upsert_metadata(repo.build_record(item, {"future_plugin_value": "kept"}))
    assert repo.load_records()[item.pano_id]["future_plugin_value"] == "kept"


def test_sequence_download_stage_uses_download_pipeline(monkeypatch, tmp_path):
    values = {f"p{i}": metadata(f"p{i}") for i in range(3)}
    sequence = VerifiedSequence("seq", tuple(values), (), True)
    calls = []

    class FakeDownloadPipeline:
        def run(self, context):
            calls.append(context.panorama.pano_id)
            return DownloadResult(
                DownloadStatus.CREATED,
                context.panorama,
                context.repository.image_path(context.panorama.pano_id),
                True,
            )

    repo = repository(tmp_path)
    context = SequenceContext(
        config={**config(), "min_delay": 0, "max_delay": 0},
        repository=repo,
        client=FakeClient(values["p0"]),
        session=object(),
        search_point=(1.0, 2.0),
        metadata=values,
        sequences=[sequence],
    )
    monkeypatch.setattr("panocrawler.pipeline.sequence.DownloadPipeline", FakeDownloadPipeline)
    monkeypatch.setattr("panocrawler.pipeline.sequence.upsert_manifest", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("panocrawler.pipeline.sequence.time.sleep", lambda _value: None)
    _download_members(context)
    assert calls == ["p0", "p1", "p2"]
    assert context.added_count == 3


def test_sequence_discovery_stages_build_linear_sequence(tmp_path):
    values = {}
    for index in range(3):
        links = []
        if index > 0:
            links.append(StreetViewLink(f"p{index - 1}", 270.0))
        if index < 2:
            links.append(StreetViewLink(f"p{index + 1}", 90.0))
        values[f"p{index}"] = StreetViewMetadata(
            **{
                **metadata(f"p{index}").__dict__,
                "lon": index * 0.00005,
                "links": tuple(links),
            }
        )

    class GraphClient:
        def find_pano_ids(self, _locations, radius=50):
            return ["p0"]

        def get_metadata(self, pano_id):
            return values[pano_id]

    context = SequenceContext(
        config={
            **config(),
            "sequence_min_length": 3,
            "sequence_max_length": 20,
            "sequence_review_min_length": 2,
            "sequence_max_step_distance": 12.0,
            "sequence_conditional_max_step_distance": 15.0,
            "sequence_link_heading_tolerance": 10.0,
            "sequence_min_turn_angle": 120.0,
            "sequence_require_date": True,
            "sequence_candidate_limit": 20,
        },
        repository=repository(tmp_path),
        client=GraphClient(),
        session=object(),
        search_point=(1.0, 0.0),
    )
    pipeline = SequencePipeline().pipeline
    for stage in pipeline.stages[:9]:
        stage.run(context)
    assert len(context.sequences) == 1
    assert context.sequences[0].eligible
    assert context.sequences[0].pano_ids == ("p0", "p1", "p2")


def test_sequence_discovery_preserves_two_member_review_sequence(tmp_path):
    values = {
        "p0": StreetViewMetadata(
            **{
                **metadata("p0").__dict__,
                "lon": 0.0,
                "links": (StreetViewLink("p1", 90.0),),
            }
        ),
        "p1": StreetViewMetadata(
            **{
                **metadata("p1").__dict__,
                "lon": 0.00005,
                "links": (StreetViewLink("p0", 270.0),),
            }
        ),
    }

    class GraphClient:
        def find_pano_ids(self, _locations, radius=50):
            return ["p0"]

        def get_metadata(self, pano_id):
            return values[pano_id]

    context = SequenceContext(
        config={
            **config(),
            "sequence_min_length": 3,
            "sequence_max_length": 20,
            "sequence_review_min_length": 2,
            "sequence_max_step_distance": 12.0,
            "sequence_conditional_max_step_distance": 15.0,
            "sequence_link_heading_tolerance": 10.0,
            "sequence_min_turn_angle": 120.0,
            "sequence_require_date": True,
            "sequence_candidate_limit": 20,
        },
        repository=repository(tmp_path),
        client=GraphClient(),
        session=object(),
        search_point=(1.0, 0.0),
    )
    for stage in SequencePipeline().pipeline.stages[:9]:
        stage.run(context)

    assert len(context.sequences) == 1
    assert context.sequences[0].pano_ids == ("p0", "p1")
    assert not context.sequences[0].eligible


def test_sequence_candidate_limit_is_observable(tmp_path):
    anchor = StreetViewMetadata(
        **{
            **metadata("p0").__dict__,
            "links": (StreetViewLink("p1", 90.0),),
        }
    )
    context = SequenceContext(
        config={**config(), "sequence_candidate_limit": 1},
        repository=repository(tmp_path),
        client=FakeClient(anchor),
        session=object(),
        search_point=(1.0, 2.0),
    )
    for stage in SequencePipeline().pipeline.stages[:4]:
        stage.run(context)

    assert context.collection_truncated
    assert set(context.metadata) == {"p0"}


def test_sequence_runner_reports_each_completed_context():
    contexts = [SimpleNamespace(added_count=1), SimpleNamespace(added_count=0)]
    observed = []

    class FakeSequencePipeline:
        def run(self, context):
            return SimpleNamespace(success=True, error=None, context=context)

    runner = SequenceCrawlRunner(FakeSequencePipeline())
    added, reports = runner.run(
        lambda: contexts.pop(0),
        target_new=2,
        max_searches=2,
        on_result=lambda context, report: observed.append((context, report)),
    )

    assert added == 1
    assert len(reports) == 2
    assert [item[0].added_count for item in observed] == [1, 0]


def test_random_download_batches_searches_and_deduplicates_panos(monkeypatch, tmp_path, capsys):
    cells = [
        SimpleNamespace(region_id="r", index=0, location=(1.0, 2.0)),
        SimpleNamespace(region_id="r", index=1, location=(1.1, 2.1)),
        SimpleNamespace(region_id="r", index=2, location=(1.2, 2.2)),
    ]

    class FakeCoverage:
        def __init__(self):
            self.records = []

        def next_cells(self, count):
            selected = cells[:count]
            del cells[:count]
            return selected

        def record(self, cell, outcome, pano_id=None):
            self.records.append((cell.index, outcome, pano_id))

        def snapshot(self):
            return {"outcomes": {}}

    class FakeClientForBatch:
        def __init__(self):
            self.calls = []

        def find_pano_ids(self, locations, radius=50):
            self.calls.append((locations, radius))
            return ["p1", "p1", "p2"]

    class FakeApplication:
        def __init__(self):
            self.config = {
                "crawl_search_batch_size": 100,
                "streetview_search_radius": 40,
                "min_delay": 0,
                "max_delay": 0,
            }
            self.client = FakeClientForBatch()
            self.downloaded = []

        def download(self, *, pano_id, zoom, attributes):
            self.downloaded.append((pano_id, attributes))
            return DownloadResult(
                DownloadStatus.CREATED,
                Panorama.from_official_metadata(metadata(pano_id)),
                tmp_path / f"{pano_id}.png",
                True,
            )

    coverage = FakeCoverage()
    app = FakeApplication()
    monkeypatch.setattr("panocrawler.cli._coverage_tracker", lambda _config: coverage)
    monkeypatch.setattr("panocrawler.cli.time.sleep", lambda _seconds: None)
    arguments = SimpleNamespace(location=None, pano_id=None, target=3, max_searches=3, zoom=None)

    assert _download_command(app, arguments) == 2
    assert len(app.client.calls) == 1
    assert len(app.client.calls[0][0]) == 3
    assert app.client.calls[0][1] == 40
    assert [item[0] for item in app.downloaded] == ["p1", "p2"]
    assert coverage.records == [
        (0, "created", "p1"),
        (1, "duplicate_pano", "p1"),
        (2, "created", "p2"),
    ]
    assert '"created": 2' in capsys.readouterr().out


def test_core_does_not_import_pipeline_or_tools():
    core_root = Path(__file__).parents[1] / "panocrawler" / "core"
    source = "\n".join(path.read_text(encoding="utf-8") for path in core_root.glob("*.py"))
    assert "panocrawler.pipeline" not in source
    assert "panocrawler.tools" not in source


def test_importing_cli_does_not_load_optional_tools():
    command = (
        "import sys; import panocrawler.cli; "
        "print(any(name.startswith('panocrawler.tools.') for name in sys.modules))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", command],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.strip() == "False"


def test_application_injects_client_cache_and_quota_config(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    repo = repository(tmp_path)
    app = create_application(
        config={
            **config(),
            "official_metadata_cache_path": str(tmp_path / "cache.json"),
            "google_api_usage_path": str(tmp_path / "usage.json"),
            "google_api_daily_quota": 321,
            "google_api_daily_soft_limit": 300,
            "google_api_quota_tracking_enabled": False,
            "tile_timeout": 9,
        },
        repository=repo,
        session=object(),
    )
    assert app.client.timeout == 9
    assert app.client.cache.path == tmp_path / "cache.json"
    assert app.client.quota.usage_path == tmp_path / "usage.json"
    assert app.client.quota.daily_quota == 321
    assert app.client.quota.soft_limit == 300
    assert not app.client.quota.enabled


def test_audit_cli_runs_without_downloader(tmp_path, capsys):
    metadata_path = tmp_path / "info.csv"
    metadata_path.write_text(
        "pano_id,lat,lon,heading,pitch,roll,date,search_point,search_point_id,step_index\n"
        "p1,1,2,90,90,0,2025-01,,unknown,\n",
        encoding="utf-8",
    )
    assert cli_main(["audit", "--input", str(metadata_path), "--json"]) == 0
    assert '"panoramas_unknown": 1' in capsys.readouterr().out
