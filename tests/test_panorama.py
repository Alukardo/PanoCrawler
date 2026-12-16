import io
import json
import pytest
import numpy as np
from pathlib import Path
from PIL import Image
import panorama.config as config_module
import panorama.download as download_module
import panorama.quota as quota_module
import panorama.search as search_module
from panorama.search import Panorama, PanoramaSearchError, infer_max_zoom
from panorama.download import (
    choose_best_zoom_for_output,
    get_tile_grid_for_canvas,
    get_width_and_height_from_zoom,
    get_panorama,
    get_panorama_stages,
    OUTPUT_SIZE,
    PanoDownloadError,
    PanoTileOutOfRangeError,
    MapsTileAPIDownloader,
)
from panorama.download import Tile
from panorama.panorama_transform import (
    PanoramaTransformer,
    apply_heading_adjustment,
)
from panorama.process_images import crop_black_edge_from_image, detect_and_crop_black_edge
from panorama.quota import GoogleAPIQuotaExceededError, GoogleAPIUsageError
from panorama.geometry import eulerAnglesToRotationMatrix


# ─── search.py ────────────────────────────────────────────────────────────────

class TestGoogleAPIQuota:
    def test_reserve_request_tracks_daily_total(self, tmp_path, monkeypatch):
        usage_path = tmp_path / "usage.json"
        monkeypatch.setattr(quota_module, "tracking_enabled", lambda: True)

        usage = quota_module.reserve_request("tile_requests", usage_path=usage_path, day="2026-05-09", soft_limit=10)

        assert usage["tile_requests"] == 1
        assert usage["estimated_total"] == 1
        data = json.loads(usage_path.read_text(encoding="utf-8"))
        assert data["2026-05-09"]["tile_requests"] == 1

    def test_reserve_request_raises_before_exceeding_soft_limit(self, tmp_path, monkeypatch):
        usage_path = tmp_path / "usage.json"
        usage_path.write_text(json.dumps({"2026-05-09": {"tile_requests": 10, "estimated_total": 10}}), encoding="utf-8")
        monkeypatch.setattr(quota_module, "tracking_enabled", lambda: True)

        with pytest.raises(GoogleAPIQuotaExceededError, match="daily soft limit"):
            quota_module.reserve_request("tile_requests", usage_path=usage_path, day="2026-05-09", soft_limit=10)

    def test_corrupted_usage_file_fails_closed(self, tmp_path):
        usage_path = tmp_path / "usage.json"
        usage_path.write_text("{broken", encoding="utf-8")

        with pytest.raises(GoogleAPIUsageError, match="corrupted"):
            quota_module.load_usage(usage_path)

    def test_reserve_request_uses_lock_file(self, tmp_path, monkeypatch):
        usage_path = tmp_path / "usage.json"
        monkeypatch.setattr(quota_module, "tracking_enabled", lambda: True)

        quota_module.reserve_request("search_requests", usage_path=usage_path, day="2026-05-09", soft_limit=10)

        assert usage_path.exists()
        assert usage_path.with_suffix(".json.lock").exists()


class TestConfigPaths:
    def test_resolve_images_path_uses_configured_images_root(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config_module, "PROJECT_ROOT", tmp_path)
        monkeypatch.setitem(config_module.cfg, "images_root", "download_cache")

        assert config_module.get_images_root() == tmp_path / "download_cache"
        assert config_module.resolve_images_path("pano") == tmp_path / "download_cache" / "pano"
        assert config_module.resolve_images_path("info.csv") == tmp_path / "download_cache" / "info.csv"

    def test_resolve_images_path_preserves_structure_for_legacy_paths(self, tmp_path, monkeypatch):
        external_root = tmp_path / "external" / "images"
        monkeypatch.setitem(config_module.cfg, "images_root", str(external_root))

        assert config_module.resolve_images_path("images/pano") == external_root / "pano"
        assert config_module.resolve_images_path("images/info.csv") == external_root / "info.csv"

    def test_images_root_can_be_overridden_by_environment(self, tmp_path, monkeypatch):
        external_root = tmp_path / "scheduled_images"
        monkeypatch.setenv("PANOCRAWLER_IMAGES_ROOT", str(external_root))
        monkeypatch.setitem(config_module.cfg, "images_root", "images")

        assert config_module.get_images_root() == external_root
        assert config_module.resolve_images_path("pano") == external_root / "pano"

    def test_empty_images_root_environment_falls_back_to_config(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config_module, "PROJECT_ROOT", tmp_path)
        monkeypatch.setenv("PANOCRAWLER_IMAGES_ROOT", "")
        monkeypatch.setitem(config_module.cfg, "images_root", "images")

        assert config_module.get_images_root() == tmp_path / "images"

    def test_resolve_project_path_expands_user_home(self):
        assert config_module.resolve_project_path("~/panos") == Path("~/panos").expanduser()


class TestGetWidthAndHeightFromZoom:
    @pytest.mark.parametrize("zoom,expected_w,expected_h", [
        (1, 4, 2),
        (2, 8, 4),
        (3, 16, 8),
        (4, 32, 16),
        (5, 64, 32),
    ])
    def test_dimensions(self, zoom, expected_w, expected_h):
        w, h = get_width_and_height_from_zoom(zoom)
        assert w == expected_w
        assert h == expected_h


class TestGetTileGridForCanvas:
    def test_exact_canvas_grid(self):
        assert get_tile_grid_for_canvas((1024, 512), (512, 512)) == (2, 1)

    def test_rounds_up_partial_tiles(self):
        assert get_tile_grid_for_canvas((1025, 513), (512, 512)) == (3, 2)

    def test_rejects_invalid_dimensions(self):
        with pytest.raises(ValueError, match="positive"):
            get_tile_grid_for_canvas((1024, 0), (512, 512))


class TestMapsTileAPIDownloader:
    def test_get_downloader_uses_environment_api_key(self, monkeypatch):
        monkeypatch.setenv("GOOGLE_API_KEY", "env-key")

        downloader = download_module.get_downloader()

        assert isinstance(downloader, MapsTileAPIDownloader)
        assert downloader.api_key == "env-key"

    def test_session_adapter_does_not_auto_retry_untracked_requests(self, monkeypatch):
        monkeypatch.setattr(download_module, "_session", None)

        session = download_module.get_session()
        adapter = session.get_adapter("https://example.test")

        assert adapter.max_retries.total == 0


    def test_iter_tiles_uses_custom_grid_and_skips_only_out_of_range(self, monkeypatch):
        downloader = MapsTileAPIDownloader(api_key="test")
        calls = []

        def fake_download_tile(pano_id, zoom, x, y, session):
            calls.append((x, y))
            if (x, y) == (1, 0):
                raise PanoTileOutOfRangeError("out")
            return Image.new("RGB", (1, 1), color=(x, y, 0))

        monkeypatch.setattr(downloader, "download_tile", fake_download_tile)

        tiles = list(downloader.iter_tiles("pano", zoom=1, session=object(), cols=2, rows=1))

        assert calls == [(0, 0), (1, 0)]
        assert [(tile.x, tile.y) for tile in tiles] == [(0, 0)]

    def test_iter_tiles_propagates_non_range_download_errors(self, monkeypatch):
        downloader = MapsTileAPIDownloader(api_key="test")

        def fake_download_tile(pano_id, zoom, x, y, session):
            raise PanoDownloadError("forbidden")

        monkeypatch.setattr(downloader, "download_tile", fake_download_tile)

        with pytest.raises(PanoDownloadError, match="forbidden"):
            list(downloader.iter_tiles("pano", zoom=1, session=object(), cols=1, rows=1))


# ─── unities.py ──────────────────────────────────────────────────────────────

class TestEulerAnglesToRotationMatrix:
    def test_returns_3x3_matrix(self):
        R = eulerAnglesToRotationMatrix([0.0, 0.0, 0.0])
        assert R.shape == (3, 3)

    def test_identity_for_zero_angles(self):
        R = eulerAnglesToRotationMatrix([0.0, 0.0, 0.0])
        expected = np.eye(3)
        np.testing.assert_array_almost_equal(R, expected)

    def test_rotation_matrix_is_orthogonal(self):
        R = eulerAnglesToRotationMatrix([0.5, 0.3, 0.1])
        # R^T R should be identity
        np.testing.assert_array_almost_equal(R.T @ R, np.eye(3), decimal=5)

    def test_determinant_is_one(self):
        R = eulerAnglesToRotationMatrix([1.0, 0.5, 0.2])
        assert abs(np.linalg.det(R) - 1.0) < 1e-5


# ─── Panorama model ──────────────────────────────────────────────────────────

class TestPanoramaModel:
    def test_valid_panorama_creation(self):
        p = Panorama(
            pano_id="test123",
            lat=25.0,
            lon=121.5,
            heading=90.0,
            pitch=0.0,
            roll=0.0,
            date="2023-05",
        )
        assert p.pano_id == "test123"
        assert p.lat == 25.0
        assert p.date == "2023-05"

    def test_optional_fields(self):
        p = Panorama(
            pano_id="test456",
            lat=40.7,
            lon=-74.0,
            heading=0.0,
        )
        assert p.pitch is None
        assert p.roll is None
        assert p.date is None

    def test_save_file_format(self):
        p = Panorama(
            pano_id="test789",
            lat=25.0,
            lon=121.5,
            heading=180.0,
            pitch=10.0,
            roll=5.0,
            date="2022-03",
        )
        buf = io.StringIO()
        p.save_to_file(buf)
        content = buf.getvalue()
        assert content == "test789,25.0,121.5,180.0,10.0,5.0,2022-03,,unknown,\n"

    def test_save_file_csv_writer(self):
        """saveFile must also work with a standard csv.writer."""
        import csv
        p = Panorama(
            pano_id="csv_test",
            lat=35.0,
            lon=139.0,
            heading=90.0,
        )
        buf = io.StringIO()
        writer = csv.writer(buf)
        p.save_to_file(writer)
        rows = list(csv.reader(io.StringIO(buf.getvalue())))
        assert rows == [["csv_test", "35.0", "139.0", "90.0", "", "", "", "", "unknown", ""]]


class TestPanoramaPipelineStages:
    @pytest.fixture
    def sample_panorama(self):
        return Panorama(
            pano_id="_-1_HSC1WAc2_lA2jmV6fw",
            lat=25.04568157378246,
            lon=121.5113594595623,
            heading=353.7138977050781,
            pitch=90.39588165283203,
            roll=359.048828125,
            date="2009-06",
            image_width=16384,
            image_height=8192,
            tile_width=512,
            tile_height=512,
            max_zoom=5,
        )

    def test_get_canvas_size_and_zoom_resolutions(self, sample_panorama):
        assert sample_panorama.get_canvas_size(1) == (1024, 512)
        assert sample_panorama.get_zoom_resolutions()[1] == (1024, 512)

    def test_choose_best_zoom_for_output(self, sample_panorama):
        assert choose_best_zoom_for_output(sample_panorama, OUTPUT_SIZE) == 1

    def test_infers_zoom_five_for_standard_google_panorama(self):
        assert infer_max_zoom(16384, 8192, 512, 512) == 5

    def test_infers_zoom_four_and_selects_zoom_two_for_lower_resolution_photo_sphere(self):
        item = Panorama(
            pano_id="lower-resolution",
            lat=0.0,
            lon=0.0,
            heading=0.0,
            image_width=5376,
            image_height=2688,
            tile_width=512,
            tile_height=512,
            max_zoom=infer_max_zoom(5376, 2688, 512, 512),
        )

        assert item.max_zoom == 4
        assert choose_best_zoom_for_output(item, OUTPUT_SIZE) == 2
        assert item.get_canvas_size(2) == (1344, 672)

    def test_crop_black_edge_from_image_removes_bottom_bar(self):
        img = Image.new("RGB", (1024, 512), color=(255, 255, 255))
        black_bar = Image.new("RGB", (1024, 96), color=(0, 0, 0))
        img.paste(black_bar, (0, 512 - 96))

        cropped = crop_black_edge_from_image(img, threshold=15)

        assert cropped.size == (832, 416)

    def test_crop_black_edge_crops_redundant_horizontal_wrap(self):
        img = Image.new("RGB", (1024, 512), color=(0, 0, 0))
        content = Image.new("RGB", (1024, 416), color=(0, 255, 0))
        left = Image.new("RGB", (192, 416), color=(255, 0, 0))
        content.paste(left, (0, 0))
        content.paste(left, (832, 0))
        img.paste(content, (0, 0))

        cropped = crop_black_edge_from_image(img, threshold=15)

        assert cropped.size == (832, 416)
        assert cropped.getpixel((0, 0)) == (255, 0, 0)
        assert cropped.getpixel((831, 0)) == (0, 255, 0)

    def test_crop_black_edge_preserves_non_redundant_horizontal_content(self):
        img = Image.new("RGB", (1024, 512), color=(0, 0, 0))
        content = Image.new("RGB", (1024, 416), color=(0, 255, 0))
        content.paste(Image.new("RGB", (192, 416), color=(255, 0, 0)), (0, 0))
        content.paste(Image.new("RGB", (192, 416), color=(0, 0, 255)), (832, 0))
        img.paste(content, (0, 0))

        cropped = crop_black_edge_from_image(img, threshold=15)

        assert cropped.size == (1024, 512)
        assert cropped.getpixel((0, 0)) == (255, 0, 0)
        assert cropped.getpixel((1023, 0)) == (0, 0, 255)
        assert cropped.getpixel((1023, 511)) == (0, 0, 255)

    def test_detect_and_crop_black_edge_creates_output_dir_without_black_edge(self, tmp_path):
        input_path = tmp_path / "input.png"
        output_path = tmp_path / "nested" / "output.png"
        Image.new("RGB", (32, 16), color=(255, 255, 255)).save(input_path)

        cropped = detect_and_crop_black_edge(input_path, output_path, threshold=15)

        assert cropped is False
        assert output_path.exists()

    def test_resize_preserves_target_output_size(self):
        img = Image.new("RGB", (1024, 416), color=(255, 255, 255))
        resized = img.resize(OUTPUT_SIZE, Image.BICUBIC)

        assert resized.size == OUTPUT_SIZE

    def test_heading_adjustment_wraps_pixels_correctly(self):
        img = Image.new("RGB", OUTPUT_SIZE)
        left = Image.new("RGB", (128, OUTPUT_SIZE[1]), color=(255, 0, 0))
        right = Image.new("RGB", (OUTPUT_SIZE[0] - 128, OUTPUT_SIZE[1]), color=(0, 255, 0))
        img.paste(left, (0, 0))
        img.paste(right, (128, 0))

        heading_norm = 353.7138977050781
        clip_x = int(heading_norm / 360.0 * OUTPUT_SIZE[0])

        clip1 = img.crop((0, 0, clip_x, OUTPUT_SIZE[1]))
        clip2 = img.crop((clip_x, 0, OUTPUT_SIZE[0], OUTPUT_SIZE[1]))
        heading_img = Image.new("RGB", OUTPUT_SIZE)
        heading_img.paste(clip2, (0, 0))
        heading_img.paste(clip1, (OUTPUT_SIZE[0] - clip_x, 0))

        assert heading_img.size == OUTPUT_SIZE
        assert heading_img.getpixel((0, 0)) == img.getpixel((clip_x, 0))

    def test_get_panorama_pipeline_with_fake_tiles(self, monkeypatch, sample_panorama):
        class PipelineDownloader:
            def iter_tiles(self, pano_id, zoom, session, cols=None, rows=None):
                for x in range(cols):
                    for y in range(rows):
                        img = Image.new("RGB", (512, 512), color=(x * 60, y * 120, 128))
                        yield Tile(x=x, y=y, image=img)

        monkeypatch.setattr("panorama.download.get_downloader", lambda: PipelineDownloader())
        monkeypatch.setattr("panorama.download.get_session", lambda: object())
        monkeypatch.setattr("panorama.download.log", __import__("logging").getLogger())
        monkeypatch.setattr(
            "panorama.download.get_panorama_transformer",
            lambda: PanoramaTransformer(orientation_mode="heading"),
        )

        result = get_panorama(pano=sample_panorama, zoom=None, session=None)

        assert isinstance(result, Image.Image)
        assert result.size == OUTPUT_SIZE
        assert result.getpixel((0, 0)) == (60, 0, 128)

    def test_get_panorama_stages_exposes_raw_base_and_final_images(self, monkeypatch, sample_panorama):
        class PipelineDownloader:
            def iter_tiles(self, pano_id, zoom, session, cols=None, rows=None):
                for x in range(cols):
                    for y in range(rows):
                        img = Image.new("RGB", (512, 512), color=(x * 60, y * 120, 128))
                        yield Tile(x=x, y=y, image=img)

        monkeypatch.setattr("panorama.download.get_downloader", lambda: PipelineDownloader())
        monkeypatch.setattr("panorama.download.get_session", lambda: object())
        monkeypatch.setattr(
            "panorama.download.get_panorama_transformer",
            lambda: PanoramaTransformer(orientation_mode="heading"),
        )

        stages = get_panorama_stages(pano=sample_panorama, zoom=None, session=None)

        assert stages.raw.size == (1024, 512)
        assert stages.base.size == OUTPUT_SIZE
        assert stages.final.size == OUTPUT_SIZE
        assert stages.downloaded_tiles == 2
        assert stages.final.getpixel((0, 0)) == apply_heading_adjustment(stages.base, sample_panorama.heading).getpixel((0, 0))

    def test_get_panorama_preserves_pano_download_error(self, monkeypatch, sample_panorama):
        class FailingDownloader:
            def iter_tiles(self, pano_id, zoom, session, cols=None, rows=None):
                raise PanoDownloadError("original failure")

        monkeypatch.setattr("panorama.download.get_downloader", lambda: FailingDownloader())
        monkeypatch.setattr("panorama.download.get_session", lambda: object())

        with pytest.raises(PanoDownloadError) as exc_info:
            get_panorama(pano=sample_panorama, zoom=None, session=None)

        assert str(exc_info.value) == "original failure"
