import io
import json
import pytest
import requests
import numpy as np
import sys
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent.parent))
import integration.build_quality_dataset as quality_dataset
import integration.sequence_audit as sequence_audit
import main
import build_training_pairs as training_pairs_module
import panorama.config as config_module
import panorama.download as download_module
import panorama.quota as quota_module
import panorama.search as search_module
from panorama.search import (
    make_search_url,
    extract_panoramas,
    search_request,
    Panorama,
    PanoramaSearchError,
)
from panorama.download import (
    choose_best_zoom_for_output,
    get_tile_grid_for_canvas,
    get_width_and_height_from_zoom,
    get_panorama,
    get_panorama_stages,
    download_by_pano_id,
    OUTPUT_SIZE,
    PanoDownloadError,
    PanoTileOutOfRangeError,
    MapsTileAPIDownloader,
)
from panorama.download import Tile
from panorama.panorama_transform import (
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
from panorama.process_images import crop_black_edge_from_image, detect_and_crop_black_edge
from panorama.quality import (
    bottom_black_edge_ratio,
    build_quality_metrics,
    sharpness_score,
)
from panorama.quota import GoogleAPIQuotaExceededError, GoogleAPIUsageError
from panorama.geometry import eulerAnglesToRotationMatrix


# ─── search.py ────────────────────────────────────────────────────────────────

class TestMakeSearchUrl:
    def test_url_contains_lat_lon(self):
        url = make_search_url(lat=25.0, lon=121.5)
        assert "25.0" in url
        assert "121.5" in url
        assert "callbackfunc" in url

    def test_url_format_valid(self):
        url = make_search_url(lat=40.7128, lon=-74.0060)
        assert url.startswith("https://maps.googleapis.com/maps/api/js/")

    def test_url_uses_configured_search_base(self, monkeypatch):
        monkeypatch.setattr(search_module, "SEARCH_URL_BASE", "https://example.test/search")
        url = make_search_url(lat=25.0, lon=121.5)
        assert url.startswith("https://example.test/search")


class TestSearchRequest:
    def test_uses_timeout_and_checks_status(self, monkeypatch):
        calls = []

        class FakeResponse:
            def raise_for_status(self):
                calls.append("raise_for_status")

        def fake_get(url, timeout):
            calls.append((url, timeout))
            return FakeResponse()

        monkeypatch.setattr("panorama.search.requests.get", fake_get)
        monkeypatch.setattr(search_module, "reserve_request", lambda category: calls.append(category))

        resp = search_request(25.0, 121.5)

        assert isinstance(resp, FakeResponse)
        assert calls[0] == "search_requests"
        assert calls[1][1] == 15
        assert calls[2] == "raise_for_status"

    def test_wraps_request_errors(self, monkeypatch):
        def fake_get(url, timeout):
            raise __import__("requests").RequestException("network down")

        monkeypatch.setattr("panorama.search.requests.get", fake_get)
        monkeypatch.setattr(search_module, "reserve_request", lambda category: None)
        monkeypatch.setattr(search_module, "record_failed_request", lambda category: None)

        with pytest.raises(PanoramaSearchError, match="Search request failed"):
            search_request(25.0, 121.5)

    def test_stops_before_request_when_quota_soft_limit_is_reached(self, monkeypatch):
        def fake_reserve_request(category):
            raise GoogleAPIQuotaExceededError("limit reached")

        monkeypatch.setattr(search_module, "reserve_request", fake_reserve_request)
        monkeypatch.setattr("panorama.search.requests.get", lambda *_args, **_kwargs: pytest.fail("request should not run"))

        with pytest.raises(PanoramaSearchError, match="limit reached"):
            search_request(25.0, 121.5)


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


class TestExtractPanoramas:
    def test_invalid_callback_raises_search_error(self):
        with pytest.raises(PanoramaSearchError, match="callbackfunc"):
            extract_panoramas("not a callback response")


# ─── download.py ─────────────────────────────────────────────────────────────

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

    def test_create_session_wraps_http_errors(self, monkeypatch):
        downloader = MapsTileAPIDownloader(api_key="test")

        class FakeResponse:
            def raise_for_status(self):
                raise requests.HTTPError("forbidden")

        monkeypatch.setattr(download_module.requests, "post", lambda *_args, **_kwargs: FakeResponse())

        with pytest.raises(PanoDownloadError, match="Failed to create tile session"):
            downloader._create_session()

    def test_create_session_requires_session_token(self, monkeypatch):
        downloader = MapsTileAPIDownloader(api_key="test")

        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {}

        monkeypatch.setattr(download_module.requests, "post", lambda *_args, **_kwargs: FakeResponse())

        with pytest.raises(PanoDownloadError, match="missing session token"):
            downloader._create_session()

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


class TestQualityMetrics:
    def _gradient_panorama(self, size=(16, 8)):
        img = Image.new("RGB", size)
        for y in range(size[1]):
            for x in range(size[0]):
                img.putpixel((x, y), ((x * 17) % 256, (y * 29) % 256, ((x + y) * 11) % 256))
        return img

    def test_bottom_black_edge_ratio_detects_bottom_bar(self):
        img = Image.new("RGB", (100, 50), color=(255, 255, 255))
        img.paste(Image.new("RGB", (100, 10), color=(0, 0, 0)), (0, 40))

        assert bottom_black_edge_ratio(img, threshold=15) == pytest.approx(0.2)

    def test_apply_heading_adjustment_wraps_by_expected_pixels(self):
        img = Image.new("RGB", (4, 1))
        img.putpixel((0, 0), (10, 0, 0))
        img.putpixel((1, 0), (20, 0, 0))
        img.putpixel((2, 0), (30, 0, 0))
        img.putpixel((3, 0), (40, 0, 0))

        adjusted = apply_heading_adjustment(img, 180)

        assert heading_shift_pixels(4, 180) == 2
        assert [adjusted.getpixel((x, 0)) for x in range(4)] == [
            (30, 0, 0),
            (40, 0, 0),
            (10, 0, 0),
            (20, 0, 0),
        ]

    def test_panorama_transformer_none_mode_skips_orientation_adjustment(self):
        img = Image.new("RGB", (4, 1))
        img.putpixel((0, 0), (10, 0, 0))
        img.putpixel((1, 0), (20, 0, 0))
        img.putpixel((2, 0), (30, 0, 0))
        img.putpixel((3, 0), (40, 0, 0))
        transformer = PanoramaTransformer(orientation_mode="none")

        adjusted = transformer.transform(img, heading=180, pitch=95.0, roll=359.0)

        assert adjusted is not img
        assert [adjusted.getpixel((x, 0)) for x in range(4)] == [
            (10, 0, 0),
            (20, 0, 0),
            (30, 0, 0),
            (40, 0, 0),
        ]

    def test_panorama_transformer_heading_mode_matches_heading_adjustment(self):
        img = self._gradient_panorama(size=(16, 8))
        transformer = PanoramaTransformer(orientation_mode="heading")

        adjusted = transformer.transform(img, heading=90.0, pitch=95.0, roll=359.0)
        expected = apply_heading_adjustment(img, 90.0)

        assert np.array_equal(np.asarray(adjusted), np.asarray(expected))

    def test_panorama_transformer_full_mode_matches_metadata_orientation_adjustment(self):
        img = self._gradient_panorama(size=(16, 8))
        transformer = PanoramaTransformer(orientation_mode="full")

        adjusted = transformer.transform(img, heading=90.0, pitch=95.0, roll=359.0)
        expected = apply_metadata_orientation_adjustment(img, heading=90.0, pitch=95.0, roll=359.0)

        assert np.array_equal(np.asarray(adjusted), np.asarray(expected))

    def test_panorama_transformer_reads_orientation_mode_config(self):
        transformer = PanoramaTransformer.from_config({"panorama_orientation_mode": "full"})

        assert transformer.orientation_mode == "full"

    def test_panorama_transformer_keeps_legacy_heading_alignment_config(self):
        disabled = PanoramaTransformer.from_config({"panorama_heading_alignment_enabled": False})
        enabled = PanoramaTransformer.from_config({"panorama_heading_alignment_enabled": True})

        assert disabled.orientation_mode == "none"
        assert enabled.orientation_mode == "heading"

    def test_panorama_transformer_rejects_invalid_orientation_mode(self):
        with pytest.raises(ValueError, match="orientation mode"):
            PanoramaTransformer(orientation_mode="pitch_only")

    def test_orientation_tools_are_exported_at_package_top_level(self):
        import panorama as panorama_package

        assert panorama_package.PanoramaTransformer is PanoramaTransformer
        assert panorama_package.apply_heading_adjustment is apply_heading_adjustment
        assert panorama_package.apply_orientation_adjustment is apply_orientation_adjustment
        assert panorama_package.apply_metadata_orientation_adjustment is apply_metadata_orientation_adjustment
        assert panorama_package.heading_shift_pixels is heading_shift_pixels

    def test_metadata_pitch_and_roll_deltas_are_normalized(self):
        assert metadata_pitch_delta_degrees(None) == 0.0
        assert metadata_pitch_delta_degrees(90.0) == 0.0
        assert metadata_pitch_delta_degrees(95.5) == pytest.approx(5.5)
        assert metadata_roll_delta_degrees(None) == 0.0
        assert metadata_roll_delta_degrees(0.0) == 0.0
        assert metadata_roll_delta_degrees(359.0) == pytest.approx(-1.0)
        assert metadata_roll_delta_degrees(7.0) == pytest.approx(7.0)

    def test_orientation_rotation_matrix_is_valid_rotation(self):
        matrix = orientation_rotation_matrix(heading=35.0, pitch_delta=-4.0, roll_delta=3.0)

        np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-12)
        assert np.linalg.det(matrix) == pytest.approx(1.0)

    def test_orientation_adjustment_identity_preserves_pixels(self):
        img = self._gradient_panorama()

        adjusted = apply_orientation_adjustment(img, resample="nearest")

        assert np.array_equal(np.asarray(adjusted), np.asarray(img))

    def test_orientation_adjustment_pure_heading_matches_wrap_shift(self):
        img = self._gradient_panorama(size=(16, 8))

        adjusted = apply_orientation_adjustment(img, heading=90.0, resample="nearest")
        expected = horizontal_wrap_shift(img, heading_shift_pixels(img.width, 90.0))

        assert np.array_equal(np.asarray(adjusted), np.asarray(expected))

    def test_orientation_adjustment_pure_heading_matches_wrap_shift_with_bilinear(self):
        img = self._gradient_panorama(size=(16, 8))

        adjusted = apply_orientation_adjustment(img, heading=90.0, resample="bilinear")
        expected = horizontal_wrap_shift(img, heading_shift_pixels(img.width, 90.0))

        assert np.array_equal(np.asarray(adjusted), np.asarray(expected))

    def test_orientation_adjustment_pitch_roll_is_nontrivial_and_keeps_size(self):
        img = self._gradient_panorama(size=(32, 16))

        adjusted = apply_orientation_adjustment(img, pitch_delta=5.0, roll_delta=-3.0, resample="bilinear")

        assert adjusted.size == img.size
        assert not np.array_equal(np.asarray(adjusted), np.asarray(img))

    def test_metadata_orientation_adjustment_uses_pitch_and_roll_normalization(self):
        img = self._gradient_panorama(size=(16, 8))

        from_metadata = apply_metadata_orientation_adjustment(
            img,
            heading=90.0,
            pitch=95.0,
            roll=359.0,
            resample="nearest",
        )
        explicit = apply_orientation_adjustment(
            img,
            heading=90.0,
            pitch_delta=5.0,
            roll_delta=-1.0,
            resample="nearest",
        )

        assert np.array_equal(np.asarray(from_metadata), np.asarray(explicit))

    def test_orientation_adjustment_rejects_unknown_resample_mode(self):
        with pytest.raises(ValueError, match="resample"):
            apply_orientation_adjustment(self._gradient_panorama(), resample="lanczos")

    def test_quality_metrics_reports_perfect_heading_alignment(self, monkeypatch):
        base = Image.new("RGB", (4, 2))
        for x in range(4):
            for y in range(2):
                base.putpixel((x, y), (x * 50, y * 50, 100))
        final = apply_heading_adjustment(base, 90)
        monkeypatch.setattr(
            "panorama.quality.get_panorama_transformer",
            lambda: PanoramaTransformer(orientation_mode="heading"),
        )

        metrics = build_quality_metrics(base, final, heading=90)

        assert metrics.heading_shift_px == 1
        assert metrics.orientation_mode == "heading"
        assert metrics.orientation_mean_abs_diff == 0.0
        assert metrics.heading_mean_abs_diff == 0.0
        assert metrics.sharpness_ratio >= 0.0

    def test_sharpness_score_is_higher_for_checkerboard_than_flat_image(self):
        flat = Image.new("RGB", (8, 8), color=(128, 128, 128))
        checker = Image.new("RGB", (8, 8))
        for x in range(8):
            for y in range(8):
                color = 255 if (x + y) % 2 else 0
                checker.putpixel((x, y), (color, color, color))

        assert sharpness_score(checker) > sharpness_score(flat)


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
            scale=[[512, 512]],
            tile=[256, 256],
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
        """saveFile must also work with csv.writer (main.py use case)."""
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
            scale=[
                [[256, 512]],
                [[512, 1024]],
                [[1024, 2048]],
                [[2048, 4096]],
                [[4096, 8192]],
                [[8192, 16384]],
            ],
            zoom_resolutions=[
                (512, 256),
                (1024, 512),
                (2048, 1024),
                (4096, 2048),
                (8192, 4096),
                (16384, 8192),
            ],
            tile=[512, 512],
        )

    def test_get_canvas_size_and_zoom_resolutions(self, sample_panorama):
        assert sample_panorama.get_canvas_size(1) == (1024, 512)
        assert sample_panorama.get_zoom_resolutions()[1] == (1024, 512)

    def test_choose_best_zoom_for_output(self, sample_panorama):
        assert choose_best_zoom_for_output(sample_panorama, OUTPUT_SIZE) == 1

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


class DummyImage:
    def save(self, path, fmt):
        Path(path).write_bytes(b"fake image bytes")


class TestFetchPanoramas:
    def test_fieldnames_are_loaded_from_config(self):
        assert main.FIELDNAMES == main._cfg["fieldnames"]

    def test_default_info_path_is_not_inside_images_dir(self):
        assert main.infoPath == Path("/Users/alukardo/Documents/NTUST/研究資料/Researchs/[2026] NeRF/images/info.csv")
        assert main.panoPath == Path("/Users/alukardo/Documents/NTUST/研究資料/Researchs/[2026] NeRF/images/pano")
        assert main.infoPath.parent != main.panoPath

    def test_main_uses_random_incremental_mode(self, monkeypatch):
        calls = []
        monkeypatch.setattr(main, "CRAWL_MODE", "random_incremental")
        monkeypatch.setattr(main, "init_info", lambda: calls.append("init"))
        monkeypatch.setattr(main, "fetch_random_incremental_panoramas", lambda: calls.append("random"))

        assert main.main() == 0
        assert calls == ["init", "random"]

    def test_main_uses_random_search_sequence_mode(self, monkeypatch):
        calls = []
        monkeypatch.setattr(main, "CRAWL_MODE", "random_search_sequence")
        monkeypatch.setattr(main, "init_info", lambda: calls.append("init"))
        monkeypatch.setattr(main, "fetch_random_sequence_panoramas", lambda: calls.append("sequence"))

        assert main.main() == 0
        assert calls == ["init", "sequence"]

    def test_main_rejects_unknown_crawl_mode(self, monkeypatch):
        calls = []
        monkeypatch.setattr(main, "CRAWL_MODE", "random_search_sequnce")
        monkeypatch.setattr(main, "init_info", lambda: calls.append("init"))
        monkeypatch.setattr(main, "fetch_panoramas", lambda *_args, **_kwargs: calls.append("fixed"))
        monkeypatch.setattr(main, "fetch_random_incremental_panoramas", lambda: calls.append("random"))
        monkeypatch.setattr(main, "fetch_random_sequence_panoramas", lambda: calls.append("sequence"))

        with pytest.raises(ValueError, match="crawl_mode"):
            main.main()

        assert calls == ["init"]

    def test_upserts_records_and_downloads_only_missing_images(self, tmp_path, monkeypatch):
        pano_dir = tmp_path / "images" / "pano"
        pano_dir.mkdir(parents=True)
        info_file = pano_dir / "info.csv"
        info_file.write_text(
            "pano_id,lat,lon,heading,pitch,roll,date\n"
            "existing,1.0,2.0,90.0,0.0,0.0,2020-01\n",
            encoding="utf-8",
        )
        (pano_dir / "existing.png").write_bytes(b"already here")

        monkeypatch.setattr(main, "panoPath", pano_dir)
        monkeypatch.setattr(main, "infoPath", info_file)
        monkeypatch.setattr(main, "get_session", lambda: object())
        monkeypatch.setattr(main.random, "uniform", lambda _a, _b: 0.0)
        monkeypatch.setattr(main.time, "sleep", lambda _delay: None)

        panos = [
            Panorama(
                pano_id="existing",
                lat=1.1,
                lon=2.2,
                heading=180.0,
                pitch=1.0,
                roll=2.0,
                date="2022-05",
            ),
            Panorama(
                pano_id="new",
                lat=3.0,
                lon=4.0,
                heading=45.0,
                pitch=0.5,
                roll=0.2,
                date="2023-07",
            ),
        ]
        monkeypatch.setattr(main, "search_panoramas", lambda lat, lon: panos)

        downloaded = []

        def fake_get_panorama(*, pano, zoom=None, session):
            downloaded.append((pano.pano_id, zoom, session))
            return DummyImage()

        monkeypatch.setattr(main, "get_panorama", fake_get_panorama)

        main.fetch_panoramas((25.0, 121.5), isCurrent=False)

        rows = list(main.csv.DictReader(info_file.open(encoding="utf-8")))
        assert rows == [
            {
                "pano_id": "existing",
                "lat": "1.1",
                "lon": "2.2",
                "heading": "180.0",
                "pitch": "1.0",
                "roll": "2.0",
                "date": "2022-05",
                "search_point": "[25.000000, 121.500000]",
                "search_point_id": main.LEGACY_SEARCH_POINT_ID,
                "step_index": "",
            },
            {
                "pano_id": "new",
                "lat": "3.0",
                "lon": "4.0",
                "heading": "45.0",
                "pitch": "0.5",
                "roll": "0.2",
                "date": "2023-07",
                "search_point": "[25.000000, 121.500000]",
                "search_point_id": main.LEGACY_SEARCH_POINT_ID,
                "step_index": "",
            },
        ]
        assert len(downloaded) == 1
        assert downloaded[0][0] == "new"
        assert downloaded[0][1] is None
        assert (pano_dir / "new.png").read_bytes() == b"fake image bytes"
        assert (pano_dir / "existing.png").read_bytes() == b"already here"

    def test_keeps_existing_file_when_write_fails_before_replace(self, tmp_path, monkeypatch):
        pano_dir = tmp_path / "images" / "pano"
        metadata_dir = tmp_path / "images"
        pano_dir.mkdir(parents=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)
        info_file = metadata_dir / "info.csv"
        original = (
            "pano_id,lat,lon,heading,pitch,roll,date\n"
            "stable,1.0,2.0,3.0,4.0,5.0,2020-01\n"
        )
        info_file.write_text(original, encoding="utf-8")

        records = {
            "stable": {
                "pano_id": "stable",
                "lat": 9.0,
                "lon": 8.0,
                "heading": 7.0,
                "pitch": 6.0,
                "roll": 5.0,
                "date": "2024-02",
            }
        }

        monkeypatch.setattr(main, "panoPath", pano_dir)
        monkeypatch.setattr(main, "infoPath", info_file)

        def fail_replace(self, target):
            raise OSError("simulated replace failure")

        monkeypatch.setattr(Path, "replace", fail_replace)

        with pytest.raises(OSError, match="simulated replace failure"):
            main.write_info_records(records)

        assert info_file.read_text(encoding="utf-8") == original
        assert not any(metadata_dir.glob("info.*.tmp"))
        assert not any(pano_dir.glob("info.*.tmp"))

    def test_current_mode_only_persists_records_without_date(self, tmp_path, monkeypatch):
        pano_dir = tmp_path / "images" / "pano"
        pano_dir.mkdir(parents=True)
        info_file = pano_dir / "info.csv"
        info_file.write_text("pano_id,lat,lon,heading,pitch,roll,date\n", encoding="utf-8")

        monkeypatch.setattr(main, "panoPath", pano_dir)
        monkeypatch.setattr(main, "infoPath", info_file)
        monkeypatch.setattr(main, "get_session", lambda: object())
        monkeypatch.setattr(main.random, "uniform", lambda _a, _b: 0.0)
        monkeypatch.setattr(main.time, "sleep", lambda _delay: None)
        monkeypatch.setattr(
            main,
            "search_panoramas",
            lambda lat, lon: [
                Panorama(pano_id="current", lat=1.0, lon=2.0, heading=3.0, date=None),
                Panorama(pano_id="history", lat=4.0, lon=5.0, heading=6.0, date="2021-01"),
            ],
        )
        monkeypatch.setattr(main, "get_panorama", lambda **_kwargs: DummyImage())

        main.fetch_panoramas((25.0, 121.5), isCurrent=True)

        rows = list(main.csv.DictReader(info_file.open(encoding="utf-8")))
        assert [row["pano_id"] for row in rows] == ["current"]
        assert rows[0]["date"] == ""
        assert rows[0]["search_point"] == "[25.000000, 121.500000]"

    def test_removes_stale_record_when_missing_image_download_fails(self, tmp_path, monkeypatch):
        monkeypatch.setattr(main, "SKIP_LOW_PANO_SEARCH", False)
        pano_dir = tmp_path / "images" / "pano"
        pano_dir.mkdir(parents=True)
        info_file = pano_dir / "info.csv"
        info_file.write_text(
            "pano_id,lat,lon,heading,pitch,roll,date\n"
            "stale,1.0,2.0,90.0,0.0,0.0,2020-01\n",
            encoding="utf-8",
        )

        monkeypatch.setattr(main, "panoPath", pano_dir)
        monkeypatch.setattr(main, "infoPath", info_file)
        monkeypatch.setattr(main, "get_session", lambda: object())
        monkeypatch.setattr(main.random, "uniform", lambda _a, _b: 0.0)
        monkeypatch.setattr(main.time, "sleep", lambda _delay: None)
        monkeypatch.setattr(
            main,
            "search_panoramas",
            lambda lat, lon: [
                Panorama(pano_id="stale", lat=1.0, lon=2.0, heading=90.0, date="2020-01"),
            ],
        )
        monkeypatch.setattr(
            main,
            "get_panorama",
            lambda **_kwargs: (_ for _ in ()).throw(PanoDownloadError("simulated failure")),
        )

        main.fetch_panoramas((25.0, 121.5), isCurrent=False)

        rows = list(main.csv.DictReader(info_file.open(encoding="utf-8")))
        assert rows == []

    def test_fetch_panoramas_persists_image_and_cleans_tmp(self, tmp_path, monkeypatch):
        monkeypatch.setattr(main, "SKIP_LOW_PANO_SEARCH", False)
        pano_dir = tmp_path / "images" / "pano"
        pano_dir.mkdir(parents=True)
        info_file = pano_dir / "info.csv"
        info_file.write_text("pano_id,lat,lon,heading,pitch,roll,date\n", encoding="utf-8")

        monkeypatch.setattr(main, "panoPath", pano_dir)
        monkeypatch.setattr(main, "infoPath", info_file)
        monkeypatch.setattr(main, "get_session", lambda: object())
        monkeypatch.setattr(main.random, "uniform", lambda _a, _b: 0.0)
        monkeypatch.setattr(main.time, "sleep", lambda _delay: None)
        monkeypatch.setattr(
            main,
            "search_panoramas",
            lambda lat, lon: [
                Panorama(pano_id="pano_a", lat=1.0, lon=2.0, heading=90.0, date="2020-01"),
            ],
        )
        monkeypatch.setattr(main, "get_panorama", lambda **_kwargs: DummyImage())

        main.fetch_panoramas((25.0, 121.5), isCurrent=False)

        assert (pano_dir / "pano_a.png").exists()
        assert not any(pano_dir.glob("*.tmp.png"))
        rows = list(main.csv.DictReader(info_file.open(encoding="utf-8")))
        assert [row["pano_id"] for row in rows] == ["pano_a"]

    def test_random_incremental_crawl_adds_target_new_panoramas(self, tmp_path, monkeypatch):
        monkeypatch.setattr(main, "SKIP_LOW_PANO_SEARCH", False)
        pano_dir = tmp_path / "images" / "pano"
        metadata_dir = tmp_path / "images"
        pano_dir.mkdir(parents=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)
        info_file = metadata_dir / "info.csv"
        info_file.write_text(
            "pano_id,lat,lon,heading,pitch,roll,date\n"
            "existing,1.0,2.0,90.0,0.0,0.0,2020-01\n",
            encoding="utf-8",
        )
        (pano_dir / "existing.png").write_bytes(b"already here")

        session = object()
        monkeypatch.setattr(main, "panoPath", pano_dir)
        monkeypatch.setattr(main, "infoPath", info_file)
        monkeypatch.setattr(main, "get_session", lambda: session)
        monkeypatch.setattr(main.time, "sleep", lambda _delay: None)
        monkeypatch.setattr(main.random, "shuffle", lambda _items: None)

        locations = iter([(10.0, 20.0), (30.0, 40.0)])
        monkeypatch.setattr(main, "random_location", lambda: next(locations))

        def fake_search(lat, lon):
            if lat == 10.0:
                return [
                    Panorama(pano_id="existing", lat=1.0, lon=2.0, heading=90.0, date="2020-01"),
                    Panorama(pano_id="new_current", lat=3.0, lon=4.0, heading=45.0, date=None),
                ]
            return [
                Panorama(pano_id="new_history", lat=5.0, lon=6.0, heading=135.0, date="2019-07"),
            ]

        downloaded = []

        def fake_get_panorama(*, pano, zoom=None, session):
            downloaded.append((pano.pano_id, zoom, session))
            return DummyImage()

        monkeypatch.setattr(main, "search_panoramas", fake_search)
        monkeypatch.setattr(main, "get_panorama", fake_get_panorama)

        added = main.fetch_random_incremental_panoramas(target_new=2, max_searches=3)

        rows = list(main.csv.DictReader(info_file.open(encoding="utf-8")))
        assert added == 2
        assert [row["pano_id"] for row in rows] == ["existing", "new_current", "new_history"]
        assert rows[1]["date"] == ""
        assert rows[2]["date"] == "2019-07"
        assert rows[0]["search_point"] == ""
        assert rows[1]["search_point"] == "[10.000000, 20.000000]"
        assert rows[2]["search_point"] == "[30.000000, 40.000000]"
        assert [item[0] for item in downloaded] == ["new_current", "new_history"]
        assert (pano_dir / "new_current.png").exists()
        assert (pano_dir / "new_history.png").exists()

    def test_fetch_panoramas_skips_search_point_with_too_few_results(self, tmp_path, monkeypatch):
        pano_dir = tmp_path / "images" / "pano"
        pano_dir.mkdir(parents=True)
        info_file = pano_dir / "info.csv"
        info_file.write_text("pano_id,lat,lon,heading,pitch,roll,date\n", encoding="utf-8")

        monkeypatch.setattr(main, "panoPath", pano_dir)
        monkeypatch.setattr(main, "infoPath", info_file)
        monkeypatch.setattr(main, "SKIP_LOW_PANO_SEARCH", True)
        monkeypatch.setattr(main, "MIN_PANOS_PER_SEARCH", 2)
        monkeypatch.setattr(main, "get_session", lambda: object())

        def fail_download(*_args, **_kwargs):
            raise AssertionError("download must not run when search is skipped")

        monkeypatch.setattr(
            main,
            "search_panoramas",
            lambda lat, lon: [Panorama(pano_id="only", lat=1.0, lon=2.0, heading=0.0, date="2020-01")],
        )
        monkeypatch.setattr(main, "get_panorama", fail_download)

        assert main.fetch_panoramas((25.0, 121.5), isCurrent=False) == 0
        rows = list(main.csv.DictReader(info_file.open(encoding="utf-8")))
        assert rows == []

    def test_fetch_panoramas_honors_disabled_skip_low_pano_search(self, tmp_path, monkeypatch):
        pano_dir = tmp_path / "images" / "pano"
        pano_dir.mkdir(parents=True)
        info_file = pano_dir / "info.csv"
        info_file.write_text("pano_id,lat,lon,heading,pitch,roll,date\n", encoding="utf-8")

        monkeypatch.setattr(main, "panoPath", pano_dir)
        monkeypatch.setattr(main, "infoPath", info_file)
        monkeypatch.setattr(main, "SKIP_LOW_PANO_SEARCH", False)
        monkeypatch.setattr(main, "MIN_PANOS_PER_SEARCH", 5)
        monkeypatch.setattr(main, "get_session", lambda: object())
        monkeypatch.setattr(main.random, "uniform", lambda _a, _b: 0.0)
        monkeypatch.setattr(main.time, "sleep", lambda _delay: None)
        monkeypatch.setattr(
            main,
            "search_panoramas",
            lambda lat, lon: [Panorama(pano_id="solo", lat=1.0, lon=2.0, heading=0.0, date="2020-01")],
        )
        monkeypatch.setattr(main, "get_panorama", lambda **_kwargs: DummyImage())

        main.fetch_panoramas((25.0, 121.5), isCurrent=False)
        rows = list(main.csv.DictReader(info_file.open(encoding="utf-8")))
        assert [row["pano_id"] for row in rows] == ["solo"]

    def test_fetch_panoramas_raises_quota_when_search_hits_soft_limit(self, tmp_path, monkeypatch):
        pano_dir = tmp_path / "images" / "pano"
        pano_dir.mkdir(parents=True)
        info_file = pano_dir / "info.csv"
        info_file.write_text("pano_id,lat,lon,heading,pitch,roll,date\n", encoding="utf-8")

        monkeypatch.setattr(main, "panoPath", pano_dir)
        monkeypatch.setattr(main, "infoPath", info_file)
        monkeypatch.setattr(main, "get_session", lambda: object())

        def quota_search(lat, lon):
            raise PanoramaSearchError("daily soft limit reached") from GoogleAPIQuotaExceededError("limit reached")

        monkeypatch.setattr(main, "search_panoramas", quota_search)
        monkeypatch.setattr(main, "get_panorama", lambda **_kwargs: pytest.fail("download must not run"))

        with pytest.raises(GoogleAPIQuotaExceededError):
            main.fetch_panoramas((25.0, 121.5), isCurrent=False)

    def test_fetch_panoramas_raises_quota_and_persists_records_when_download_hits_soft_limit(self, tmp_path, monkeypatch):
        monkeypatch.setattr(main, "SKIP_LOW_PANO_SEARCH", False)
        pano_dir = tmp_path / "images" / "pano"
        pano_dir.mkdir(parents=True)
        info_file = pano_dir / "info.csv"
        info_file.write_text("pano_id,lat,lon,heading,pitch,roll,date,search_point\n", encoding="utf-8")

        monkeypatch.setattr(main, "panoPath", pano_dir)
        monkeypatch.setattr(main, "infoPath", info_file)
        monkeypatch.setattr(main, "get_session", lambda: object())
        monkeypatch.setattr(main.random, "uniform", lambda _a, _b: 0.0)
        monkeypatch.setattr(main.time, "sleep", lambda _delay: None)
        monkeypatch.setattr(
            main,
            "search_panoramas",
            lambda lat, lon: [
                Panorama(pano_id="quota_only", lat=1.0, lon=2.0, heading=90.0, date="2020-01"),
            ],
        )

        def quota_download(*_args, **_kwargs):
            raise PanoDownloadError("daily soft limit") from GoogleAPIQuotaExceededError("limit reached")

        monkeypatch.setattr(main, "get_panorama", quota_download)

        with pytest.raises(GoogleAPIQuotaExceededError):
            main.fetch_panoramas((25.0, 121.5), isCurrent=False)

        rows = list(main.csv.DictReader(info_file.open(encoding="utf-8")))
        assert rows == []
        assert not any(pano_dir.glob("*.tmp.png"))

    def test_main_breaks_fixed_loop_on_quota(self, monkeypatch):
        calls: list[Tuple[float, float]] = []

        def fake_fetch(loc, isCurrent):
            calls.append(loc)
            if len(calls) == 1:
                raise GoogleAPIQuotaExceededError("limit reached")
            return 0

        monkeypatch.setattr(main, "CRAWL_MODE", "fixed")
        monkeypatch.setattr(main, "locList", [(1.0, 2.0), (3.0, 4.0)])
        monkeypatch.setattr(main, "init_info", lambda: None)
        monkeypatch.setattr(main, "fetch_panoramas", fake_fetch)

        assert main.main() == 0
        assert calls == [(1.0, 2.0)]


class TestSchemaMigration:
    """Legacy ``info.csv`` rows (pre-sequence schema) must keep working."""

    def test_load_info_records_backfills_legacy_fields(self, tmp_path, monkeypatch):
        info_file = tmp_path / "info.csv"
        info_file.write_text(
            "pano_id,lat,lon,heading,pitch,roll,date,search_point\n"
            "old,1.0,2.0,90.0,0.0,0.0,2020-01,\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(main, "infoPath", info_file)

        records = main.load_info_records()

        assert "old" in records
        assert records["old"]["search_point_id"] == main.LEGACY_SEARCH_POINT_ID

    def test_load_info_records_preserves_existing_sequence_fields(self, tmp_path, monkeypatch):
        info_file = tmp_path / "info.csv"
        info_file.write_text(
            "pano_id,lat,lon,heading,pitch,roll,date,search_point,search_point_id\n"
            "seq,1.0,2.0,90.0,0.0,0.0,2023-04,,anchor_pano\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(main, "infoPath", info_file)

        records = main.load_info_records()

        assert records["seq"]["search_point_id"] == "anchor_pano"

    def test_legacy_csv_round_trip_persists_backfilled_fields(self, tmp_path, monkeypatch):
        info_file = tmp_path / "info.csv"
        info_file.write_text(
            "pano_id,lat,lon,heading,pitch,roll,date,search_point\n"
            "old,1.0,2.0,90.0,0.0,0.0,2020-01,\n",
            encoding="utf-8",
        )
        pano_dir = tmp_path / "pano"
        pano_dir.mkdir()
        monkeypatch.setattr(main, "infoPath", info_file)
        monkeypatch.setattr(main, "panoPath", pano_dir)

        records = main.load_info_records()
        main.write_info_records(records)

        rewritten = list(main.csv.DictReader(info_file.open(encoding="utf-8")))
        assert rewritten[0]["search_point_id"] == main.LEGACY_SEARCH_POINT_ID
        assert rewritten[0]["date"] == "2020-01"


class TestSequenceCrawl:
    """Sequence-aware crawl groups by date and walks along heading."""

    def test_pick_sequence_cluster_picks_largest_group(self):
        panos = [
            Panorama(pano_id="a1", lat=1.0, lon=2.0, heading=0.0, date="2010-01"),
            Panorama(pano_id="b1", lat=1.0, lon=2.0, heading=10.0, date="2023-04"),
            Panorama(pano_id="b2", lat=1.0, lon=2.0001, heading=12.0, date="2023-04"),
            Panorama(pano_id="b3", lat=1.0, lon=2.0002, heading=13.0, date="2023-04"),
            Panorama(pano_id="c1", lat=1.0, lon=2.0, heading=20.0, date="2019-08"),
        ]
        cluster = main.pick_sequence_cluster(panos)
        assert [p.pano_id for p in cluster] == ["b1", "b2", "b3"]

    def test_pick_sequence_cluster_breaks_ties_by_most_recent_date(self):
        panos = [
            Panorama(pano_id="x", lat=1.0, lon=2.0, heading=0.0, date="2010-01"),
            Panorama(pano_id="y", lat=1.0, lon=2.0, heading=0.0, date="2023-04"),
        ]
        cluster = main.pick_sequence_cluster(panos)
        assert [p.pano_id for p in cluster] == ["y"]

    def test_pick_sequence_cluster_falls_back_to_anchor_when_all_dates_missing(self, caplog):
        """全 None 是 best_key='' 且 size>1 的特例。"""
        panos = [
            Panorama(pano_id="a", lat=1.0, lon=2.0, heading=0.0, date=None),
            Panorama(pano_id="b", lat=1.0, lon=2.0001, heading=10.0, date=None),
            Panorama(pano_id="c", lat=1.0, lon=2.0002, heading=20.0, date=None),
        ]
        caplog.set_level("WARNING", logger=main.__name__)
        cluster = main.pick_sequence_cluster(panos)
        assert [p.pano_id for p in cluster] == ["a"]
        assert any("undated" in rec.message for rec in caplog.records)

    def test_pick_sequence_cluster_falls_back_when_undated_group_is_largest(self, caplog):
        """Regression: GSV 有时只标极少数 pano 的 date,其余全 current(None)。
        旧逻辑会选 None 组(最大)作 cluster,把多条街道的 current 错聚成一个 sequence。
        """
        panos = [
            Panorama(pano_id="historic", lat=1.0, lon=2.0, heading=0.0, date="2020-01"),
            Panorama(pano_id="curr1", lat=1.0001, lon=2.0, heading=0.0, date=None),
            Panorama(pano_id="curr2", lat=1.0002, lon=2.0, heading=0.0, date=None),
            Panorama(pano_id="curr3", lat=1.0003, lon=2.0, heading=0.0, date=None),
            Panorama(pano_id="curr4", lat=1.0004, lon=2.0, heading=0.0, date=None),
        ]
        caplog.set_level("WARNING", logger=main.__name__)
        cluster = main.pick_sequence_cluster(panos)
        assert [p.pano_id for p in cluster] == ["curr1"], (
            "None group(4 个)是最大组但不能聚合,降级为 anchor-only"
        )
        assert any("undated" in rec.message for rec in caplog.records)

    def test_pick_sequence_cluster_keeps_single_undated(self):
        """单个 None pano 是正常 current capture,不退化。"""
        panos = [
            Panorama(pano_id="curr", lat=1.0, lon=2.0, heading=0.0, date=None),
        ]
        cluster = main.pick_sequence_cluster(panos)
        assert [p.pano_id for p in cluster] == ["curr"]

    def test_pick_sequence_cluster_prefers_largest_dated_group(self):
        """有具体 date 的 group 大于 None group 时,正常选历史 group。"""
        panos = [
            Panorama(pano_id="curr", lat=1.0, lon=2.0, heading=0.0, date=None),
            Panorama(pano_id="h1", lat=1.0, lon=2.0, heading=0.0, date="2020-01"),
            Panorama(pano_id="h2", lat=1.0001, lon=2.0, heading=0.0, date="2020-01"),
            Panorama(pano_id="h3", lat=1.0002, lon=2.0, heading=0.0, date="2020-01"),
        ]
        cluster = main.pick_sequence_cluster(panos)
        assert [p.pano_id for p in cluster] == ["h1", "h2", "h3"]

    def test_pick_sequence_cluster_empty_input_returns_empty(self):
        assert main.pick_sequence_cluster([]) == []

    def test_select_sequence_neighbor_matches_when_dates_present(self):
        neighbors = [
            Panorama(pano_id="other", lat=1.0, lon=2.0, heading=0.0, date="2020-01"),
            Panorama(pano_id="match", lat=1.0, lon=2.0, heading=0.0, date="2023-04"),
        ]
        result = main._select_sequence_neighbor(
            neighbors, anchor_date="2023-04", seen_ids=set()
        )
        assert result is not None and result.pano_id == "match"

    def test_select_sequence_neighbor_matches_current_session(self):
        """``None`` date 在 Street View 响应里代表 current/latest sweep,不是缺失。
        anchor 与 neighbor 都没 date 表示沿街连续 current capture,合法 same-session。"""
        neighbors = [
            Panorama(pano_id="historic", lat=1.0, lon=2.0, heading=0.0, date="2020-01"),
            Panorama(pano_id="current", lat=1.0, lon=2.0, heading=0.0, date=None),
        ]
        result = main._select_sequence_neighbor(
            neighbors, anchor_date="", seen_ids=set()
        )
        assert result is not None and result.pano_id == "current", (
            "anchor 与 neighbor 都是 current(date=None)时应当匹配,"
            "这是合法的 current-session 沿街 walk"
        )

    def test_select_sequence_neighbor_current_does_not_match_historic(self):
        """current anchor(date=None)不应吃掉历史 neighbor(具体 YYYY-MM)。"""
        neighbors = [
            Panorama(pano_id="historic", lat=1.0, lon=2.0, heading=0.0, date="2020-01"),
        ]
        result = main._select_sequence_neighbor(
            neighbors, anchor_date="", seen_ids=set()
        )
        assert result is None

    def test_walk_sequence_works_on_current_anchor(self, monkeypatch):
        """current-session walk:anchor.date=None + neighbor.date=None 应该正常 walk。"""
        downloaded: list[str] = []
        # 用 nonlocal 计数器生成唯一 pano_id,避免相邻 8m 步进的浮点坐标格式化
        # 后撞 id 被 seen_ids 跳过。
        step_index = {"n": 0}

        def fake_search(lat, lon):
            step_index["n"] += 1
            return [Panorama(
                pano_id=f"current_step_{step_index['n']}",
                lat=lat, lon=lon, heading=0.0, date=None,
            )]

        def fake_download(pano, records, session, search_point, **kwargs):
            downloaded.append(pano.pano_id)
            return True

        monkeypatch.setattr(main, "search_panoramas", fake_search)
        monkeypatch.setattr(main, "download_missing_panorama", fake_download)
        # Prevent _walk_sequence's persistence call from clobbering the real
        # info.csv when download is faked to succeed.
        monkeypatch.setattr(main, "write_info_records", lambda _records: None)
        monkeypatch.setattr(main.time, "sleep", lambda _s: None)

        anchor = Panorama(pano_id="anchor", lat=0.0, lon=0.0, heading=0.0, date=None)
        added = main._walk_sequence(
            anchor=anchor,
            initial_heading=0.0,
            search_point_id="anchor",
            records={},
            session=None,
            seed_search_point=(0.0, 0.0),
            max_extra=3,
            step_meters=8.0,
            target_new=10,
            current_added=0,
            seen_ids={"anchor"},
        )
        assert added == 3, (
            "current anchor 沿街走应该能吸收同样 current 的 neighbors;"
            "之前过度防御错误地禁掉了这条合法路径"
        )
        assert downloaded == ["current_step_1", "current_step_2", "current_step_3"]

    def test_walk_sequence_writes_signed_step_index(self, monkeypatch):
        """direction_sign should make _walk_sequence persist +N (forward) or -N (backward)."""
        captured: list[int | None] = []
        counter = {"n": 0}

        def fake_search(lat, lon):
            counter["n"] += 1
            return [Panorama(pano_id=f"p{counter['n']}", lat=lat, lon=lon, heading=0.0, date=None)]

        def fake_download(pano, records, session, search_point, **kwargs):
            captured.append(kwargs.get("step_index"))
            return True

        monkeypatch.setattr(main, "search_panoramas", fake_search)
        monkeypatch.setattr(main, "download_missing_panorama", fake_download)
        monkeypatch.setattr(main, "write_info_records", lambda _records: None)
        monkeypatch.setattr(main.time, "sleep", lambda _s: None)

        anchor = Panorama(pano_id="anchor", lat=0.0, lon=0.0, heading=0.0, date=None)

        # Forward walk: +1, +2, +3
        main._walk_sequence(
            anchor=anchor, initial_heading=0.0, search_point_id="anchor",
            records={}, session=None, seed_search_point=(0.0, 0.0),
            max_extra=3, step_meters=8.0, target_new=10, current_added=0,
            seen_ids={"anchor"}, direction_sign=+1,
        )
        # Backward walk (fresh state): -1, -2, -3
        counter["n"] = 100
        main._walk_sequence(
            anchor=anchor, initial_heading=180.0, search_point_id="anchor",
            records={}, session=None, seed_search_point=(0.0, 0.0),
            max_extra=3, step_meters=8.0, target_new=10, current_added=0,
            seen_ids={"anchor"}, direction_sign=-1,
        )
        assert captured == [1, 2, 3, -1, -2, -3]

    def test_build_info_row_persists_step_index(self):
        pano = Panorama(pano_id="x", lat=1.0, lon=2.0, heading=0.0, date="2023-04")
        # Anchor cluster: step 0
        row_anchor = main.build_info_row(pano, (1.0, 2.0), search_point_id="x", step_index=0)
        assert row_anchor["step_index"] == 0
        # Forward step
        row_fwd = main.build_info_row(pano, (1.0, 2.0), search_point_id="x", step_index=2)
        assert row_fwd["step_index"] == 2
        # Backward step
        row_bwd = main.build_info_row(pano, (1.0, 2.0), search_point_id="x", step_index=-3)
        assert row_bwd["step_index"] == -3
        # Legacy / random crawl: empty string
        row_legacy = main.build_info_row(pano, (1.0, 2.0), search_point_id="x")
        assert row_legacy["step_index"] == ""

    def test_haversine_meters_sanity(self):
        """Smoke-check the great-circle helper used by the distance cap."""
        # 1° of latitude on a spherical Earth (R=6,371 km) ≈ 111.2 km.
        d_lat = main.haversine_meters(0.0, 0.0, 1.0, 0.0)
        assert 111_000 < d_lat < 111_400
        # Same point → 0.
        assert main.haversine_meters(35.0, 121.0, 35.0, 121.0) == 0.0
        # ~1 m sanity (1 m ≈ 1/111_194 deg of latitude).
        d_one = main.haversine_meters(0.0, 0.0, 1.0 / 111_194.0, 0.0)
        assert 0.95 < d_one < 1.05

    def test_walk_sequence_stops_when_candidate_too_far(self, monkeypatch):
        """max_step_distance must reject the first far candidate and stop early."""
        counter = {"n": 0}
        captured: list[int | None] = []

        def fake_search(lat, lon):
            counter["n"] += 1
            # Place candidate ~80 m north of the search point so its distance
            # from the previous step is well above the 12 m cap.
            return [Panorama(
                pano_id=f"far_{counter['n']}",
                lat=lat + 0.000719, lon=lon, heading=0.0, date=None,
            )]

        def fake_download(pano, records, session, search_point, **kwargs):
            captured.append(kwargs.get("step_index"))
            return True

        monkeypatch.setattr(main, "search_panoramas", fake_search)
        monkeypatch.setattr(main, "download_missing_panorama", fake_download)
        monkeypatch.setattr(main, "write_info_records", lambda _records: None)
        monkeypatch.setattr(main.time, "sleep", lambda _s: None)

        anchor = Panorama(pano_id="anchor", lat=0.0, lon=0.0, heading=0.0, date=None)
        added = main._walk_sequence(
            anchor=anchor, initial_heading=0.0, search_point_id="anchor",
            records={}, session=None, seed_search_point=(0.0, 0.0),
            max_extra=5, step_meters=8.0, target_new=10, current_added=0,
            seen_ids={"anchor"}, direction_sign=+1, max_step_distance=12.0,
        )
        assert added == 0
        assert captured == []

    def test_walk_sequence_walks_near_then_stops_on_far_candidate(self, monkeypatch):
        """First 3 steps land within 8 m → downloaded; 4th lands ~58 m → walk stops."""
        counter = {"n": 0}
        captured: list[int | None] = []

        def fake_search(lat, lon):
            counter["n"] += 1
            if counter["n"] <= 3:
                # Near candidate exactly at the 8 m search point — distance
                # from previous step ≈ step_meters, comfortably under cap.
                return [Panorama(pano_id=f"near_{counter['n']}",
                                 lat=lat, lon=lon, heading=0.0, date=None)]
            # Far candidate: GSV's nearest same-date pano sits ~50 m north of
            # the search point → ~58 m from previous step → over the 12 m cap.
            return [Panorama(pano_id=f"far_{counter['n']}",
                             lat=lat + 0.000449, lon=lon, heading=0.0, date=None)]

        def fake_download(pano, records, session, search_point, **kwargs):
            captured.append(kwargs.get("step_index"))
            return True

        monkeypatch.setattr(main, "search_panoramas", fake_search)
        monkeypatch.setattr(main, "download_missing_panorama", fake_download)
        monkeypatch.setattr(main, "write_info_records", lambda _records: None)
        monkeypatch.setattr(main.time, "sleep", lambda _s: None)

        anchor = Panorama(pano_id="anchor", lat=0.0, lon=0.0, heading=0.0, date=None)
        added = main._walk_sequence(
            anchor=anchor, initial_heading=0.0, search_point_id="anchor",
            records={}, session=None, seed_search_point=(0.0, 0.0),
            max_extra=10, step_meters=8.0, target_new=20, current_added=0,
            seen_ids={"anchor"}, direction_sign=+1, max_step_distance=12.0,
        )
        assert added == 3
        assert captured == [1, 2, 3]

    def test_walk_sequence_retries_transient_download_failure(self, monkeypatch):
        """Attempt 1 raises a transient error; attempt 2 succeeds → step is recorded."""
        counter = {"search": 0}
        attempts: list[str] = []
        captured: list[int | None] = []

        def fake_search(lat, lon):
            counter["search"] += 1
            return [Panorama(pano_id=f"near_{counter['search']}",
                             lat=lat, lon=lon, heading=0.0, date=None)]

        def fake_download(pano, records, session, search_point, **kwargs):
            attempts.append(pano.pano_id)
            # First attempt at the very first walk step fails transiently.
            if pano.pano_id == "near_1" and attempts.count("near_1") == 1:
                raise PanoDownloadError("transient tile fetch error")
            captured.append(kwargs.get("step_index"))
            return True

        monkeypatch.setattr(main, "search_panoramas", fake_search)
        monkeypatch.setattr(main, "download_missing_panorama", fake_download)
        monkeypatch.setattr(main, "write_info_records", lambda _records: None)
        monkeypatch.setattr(main.time, "sleep", lambda _s: None)
        monkeypatch.setattr(main, "SEQUENCE_DOWNLOAD_RETRIES", 2)

        anchor = Panorama(pano_id="anchor", lat=0.0, lon=0.0, heading=0.0, date=None)
        added = main._walk_sequence(
            anchor=anchor, initial_heading=0.0, search_point_id="anchor",
            records={}, session=None, seed_search_point=(0.0, 0.0),
            max_extra=2, step_meters=8.0, target_new=10, current_added=0,
            seen_ids={"anchor"}, direction_sign=+1, max_step_distance=None,
        )
        # Both steps end up downloaded — step+1 only after a retry.
        assert added == 2
        assert captured == [1, 2]
        assert attempts.count("near_1") == 2  # initial + 1 retry
        assert attempts.count("near_2") == 1

    def test_walk_sequence_skips_step_after_all_retries_fail(self, monkeypatch):
        """Persistent failure on one step leaves a step_index gap; walk continues."""
        attempts = {"step1": 0}
        counter = {"search": 0}
        captured: list[int | None] = []

        def fake_search(lat, lon):
            counter["search"] += 1
            return [Panorama(pano_id=f"near_{counter['search']}",
                             lat=lat, lon=lon, heading=0.0, date=None)]

        def fake_download(pano, records, session, search_point, **kwargs):
            if pano.pano_id == "near_1":
                attempts["step1"] += 1
                raise PanoDownloadError("permanent tile failure")
            captured.append(kwargs.get("step_index"))
            return True

        monkeypatch.setattr(main, "search_panoramas", fake_search)
        monkeypatch.setattr(main, "download_missing_panorama", fake_download)
        monkeypatch.setattr(main, "write_info_records", lambda _records: None)
        monkeypatch.setattr(main.time, "sleep", lambda _s: None)
        monkeypatch.setattr(main, "SEQUENCE_DOWNLOAD_RETRIES", 2)

        anchor = Panorama(pano_id="anchor", lat=0.0, lon=0.0, heading=0.0, date=None)
        added = main._walk_sequence(
            anchor=anchor, initial_heading=0.0, search_point_id="anchor",
            records={}, session=None, seed_search_point=(0.0, 0.0),
            max_extra=3, step_meters=8.0, target_new=10, current_added=0,
            seen_ids={"anchor"}, direction_sign=+1, max_step_distance=None,
        )
        # step+1 retried twice and skipped; walk continued to +2 and +3.
        assert attempts["step1"] == 2
        assert added == 2
        assert captured == [2, 3]

    def test_walk_sequence_quota_error_short_circuits_retry(self, monkeypatch):
        """A quota error on attempt 1 must propagate without retrying."""
        call_count = {"n": 0}

        def fake_search(lat, lon):
            return [Panorama(pano_id="quota_pano", lat=lat, lon=lon,
                             heading=0.0, date=None)]

        def fake_download(pano, records, session, search_point, **kwargs):
            call_count["n"] += 1
            raise GoogleAPIQuotaExceededError("daily quota exceeded")

        monkeypatch.setattr(main, "search_panoramas", fake_search)
        monkeypatch.setattr(main, "download_missing_panorama", fake_download)
        monkeypatch.setattr(main, "write_info_records", lambda _records: None)
        monkeypatch.setattr(main.time, "sleep", lambda _s: None)
        monkeypatch.setattr(main, "SEQUENCE_DOWNLOAD_RETRIES", 3)

        anchor = Panorama(pano_id="anchor", lat=0.0, lon=0.0, heading=0.0, date=None)
        with pytest.raises(GoogleAPIQuotaExceededError):
            main._walk_sequence(
                anchor=anchor, initial_heading=0.0, search_point_id="anchor",
                records={}, session=None, seed_search_point=(0.0, 0.0),
                max_extra=5, step_meters=8.0, target_new=10, current_added=0,
                seen_ids={"anchor"}, direction_sign=+1, max_step_distance=None,
            )
        # download was called exactly once — retry path was bypassed.
        assert call_count["n"] == 1

    def test_step_lat_lon_moves_north_and_east(self):
        # 8 m due north → only latitude changes.
        new_lat, new_lon = main.step_lat_lon(0.0, 0.0, heading_deg=0.0, distance_m=8.0)
        assert new_lat > 0.0
        assert abs(new_lon) < 1e-9
        # 8 m due east at the equator → only longitude changes (within float noise).
        new_lat_e, new_lon_e = main.step_lat_lon(0.0, 0.0, heading_deg=90.0, distance_m=8.0)
        assert new_lon_e > 0.0
        assert abs(new_lat_e) < 1e-9

    def test_fetch_random_sequence_groups_by_date_and_skips_cross_year(self, tmp_path, monkeypatch):
        pano_dir = tmp_path / "images" / "pano"
        pano_dir.mkdir(parents=True)
        info_file = pano_dir / "info.csv"
        info_file.write_text(
            ",".join(main.FIELDNAMES) + "\n",
            encoding="utf-8",
        )

        monkeypatch.setattr(main, "panoPath", pano_dir)
        monkeypatch.setattr(main, "infoPath", info_file)
        monkeypatch.setattr(main, "get_session", lambda: object())
        monkeypatch.setattr(main.time, "sleep", lambda _delay: None)
        monkeypatch.setattr(main.random, "uniform", lambda _a, _b: 0.0)
        monkeypatch.setattr(main, "random_location", lambda: (10.0, 20.0))
        monkeypatch.setattr(main, "SKIP_LOW_PANO_SEARCH", False)

        panos = [
            Panorama(pano_id="hist_2010", lat=1.0, lon=2.0, heading=0.0, date="2010-01"),
            Panorama(pano_id="anchor", lat=1.0, lon=2.0, heading=10.0, date="2023-04"),
            Panorama(pano_id="follower", lat=1.0, lon=2.0001, heading=12.0, date="2023-04"),
            Panorama(pano_id="hist_2019", lat=1.0, lon=2.0, heading=20.0, date="2019-08"),
        ]
        monkeypatch.setattr(main, "search_panoramas", lambda lat, lon: panos)

        downloaded: list[str] = []

        def fake_get_panorama(*, pano, zoom=None, session):
            downloaded.append(pano.pano_id)
            return DummyImage()

        monkeypatch.setattr(main, "get_panorama", fake_get_panorama)

        added = main.fetch_random_sequence_panoramas(
            target_new=2, max_searches=1, walk_enabled=False,
        )

        assert added == 2
        # Cross-year duplicates must be excluded.
        assert downloaded == ["anchor", "follower"]
        rows = list(main.csv.DictReader(info_file.open(encoding="utf-8")))
        assert [row["pano_id"] for row in rows] == ["anchor", "follower"]
        assert all(row["search_point_id"] == "anchor" for row in rows)

    def test_fetch_random_sequence_walks_along_heading_when_enabled(self, tmp_path, monkeypatch):
        pano_dir = tmp_path / "images" / "pano"
        pano_dir.mkdir(parents=True)
        info_file = pano_dir / "info.csv"
        info_file.write_text(
            ",".join(main.FIELDNAMES) + "\n",
            encoding="utf-8",
        )

        monkeypatch.setattr(main, "panoPath", pano_dir)
        monkeypatch.setattr(main, "infoPath", info_file)
        monkeypatch.setattr(main, "get_session", lambda: object())
        monkeypatch.setattr(main.time, "sleep", lambda _delay: None)
        monkeypatch.setattr(main.random, "uniform", lambda _a, _b: 0.0)
        monkeypatch.setattr(main, "random_location", lambda: (0.0, 0.0))
        monkeypatch.setattr(main, "SKIP_LOW_PANO_SEARCH", False)

        seed = [
            Panorama(pano_id="anchor", lat=0.0, lon=0.0, heading=0.0, date="2023-04"),
        ]
        # Two more same-date panos discovered via heading walk; third step yields
        # only a cross-date duplicate so the walk stops.
        walks = [
            [Panorama(pano_id="walk1", lat=0.0001, lon=0.0, heading=0.0, date="2023-04")],
            [Panorama(pano_id="walk2", lat=0.0002, lon=0.0, heading=0.0, date="2023-04")],
            [Panorama(pano_id="stale", lat=0.0003, lon=0.0, heading=0.0, date="2010-01")],
        ]
        search_calls: list[Tuple[float, float]] = []

        def fake_search(lat, lon):
            search_calls.append((lat, lon))
            if len(search_calls) == 1:
                return seed
            return walks[len(search_calls) - 2]

        monkeypatch.setattr(main, "search_panoramas", fake_search)
        monkeypatch.setattr(main, "get_panorama", lambda **_kwargs: DummyImage())

        added = main.fetch_random_sequence_panoramas(
            target_new=10,
            max_searches=1,
            walk_enabled=True,
            walk_bidirectional=False,
            max_sequence_length=12,
            step_meters=8.0,
        )

        assert added == 3
        # 1 seed search + 3 walk searches (last hits cross-date and stops).
        assert len(search_calls) == 4
        rows = list(main.csv.DictReader(info_file.open(encoding="utf-8")))
        assert [row["pano_id"] for row in rows] == ["anchor", "walk1", "walk2"]
        assert {row["search_point_id"] for row in rows} == {"anchor"}

    def test_fetch_random_sequence_walk_follows_candidate_heading_on_curves(self, tmp_path, monkeypatch):
        """Each step must use the candidate's own heading, not the anchor's."""
        pano_dir = tmp_path / "images" / "pano"
        pano_dir.mkdir(parents=True)
        info_file = pano_dir / "info.csv"
        info_file.write_text(",".join(main.FIELDNAMES) + "\n", encoding="utf-8")

        monkeypatch.setattr(main, "panoPath", pano_dir)
        monkeypatch.setattr(main, "infoPath", info_file)
        monkeypatch.setattr(main, "get_session", lambda: object())
        monkeypatch.setattr(main.time, "sleep", lambda _delay: None)
        monkeypatch.setattr(main.random, "uniform", lambda _a, _b: 0.0)
        monkeypatch.setattr(main, "random_location", lambda: (0.0, 0.0))
        monkeypatch.setattr(main, "SKIP_LOW_PANO_SEARCH", False)

        # Anchor points north (heading=0). The first candidate points EAST
        # (heading=90), so the second walk step must search east of candidate,
        # not further north along the anchor's heading.
        seed = [Panorama(pano_id="anchor", lat=0.0, lon=0.0, heading=0.0, date="2023-04")]
        walk1 = [Panorama(pano_id="walk1", lat=0.001, lon=0.0, heading=90.0, date="2023-04")]
        walk2 = [Panorama(pano_id="walk2", lat=0.001, lon=0.001, heading=90.0, date="2023-04")]

        search_calls: list[Tuple[float, float]] = []
        responses = [seed, walk1, walk2]

        def fake_search(lat, lon):
            search_calls.append((lat, lon))
            if len(search_calls) <= len(responses):
                return responses[len(search_calls) - 1]
            return []  # Walk terminates naturally.

        monkeypatch.setattr(main, "search_panoramas", fake_search)
        monkeypatch.setattr(main, "get_panorama", lambda **_kwargs: DummyImage())

        added = main.fetch_random_sequence_panoramas(
            target_new=10,
            max_searches=1,
            walk_enabled=True,
            walk_bidirectional=False,
            max_sequence_length=12,
            step_meters=8.0,
            max_step_distance=None,  # fixture builds candidates at unit-test-scale offsets
        )

        assert added == 3
        # Walk #1 was issued strictly north of anchor (lat>0, lon=0). Walk #2,
        # taken from walk1 along its east heading, must have moved east.
        (_seed_lat, _seed_lon) = search_calls[0]
        walk1_search_lat, walk1_search_lon = search_calls[1]
        walk2_search_lat, walk2_search_lon = search_calls[2]
        assert walk1_search_lat > 0 and abs(walk1_search_lon) < 1e-9, search_calls
        assert walk2_search_lon > walk1_search_lon, search_calls

    def test_fetch_random_sequence_walks_bidirectionally(self, tmp_path, monkeypatch):
        """Forward + backward walks share seen_ids and extend in both directions."""
        pano_dir = tmp_path / "images" / "pano"
        pano_dir.mkdir(parents=True)
        info_file = pano_dir / "info.csv"
        info_file.write_text(",".join(main.FIELDNAMES) + "\n", encoding="utf-8")

        monkeypatch.setattr(main, "panoPath", pano_dir)
        monkeypatch.setattr(main, "infoPath", info_file)
        monkeypatch.setattr(main, "get_session", lambda: object())
        monkeypatch.setattr(main.time, "sleep", lambda _delay: None)
        monkeypatch.setattr(main.random, "uniform", lambda _a, _b: 0.0)
        monkeypatch.setattr(main, "random_location", lambda: (0.0, 0.0))
        monkeypatch.setattr(main, "SKIP_LOW_PANO_SEARCH", False)

        seed = [Panorama(pano_id="anchor", lat=0.0, lon=0.0, heading=0.0, date="2023-04")]
        # Forward (north): one candidate then exhausted.
        fwd1 = [Panorama(pano_id="fwd1", lat=0.001, lon=0.0, heading=0.0, date="2023-04")]
        fwd_end: list[Panorama] = []
        # Backward (south): two candidates then exhausted.
        bwd1 = [Panorama(pano_id="bwd1", lat=-0.001, lon=0.0, heading=180.0, date="2023-04")]
        bwd2 = [Panorama(pano_id="bwd2", lat=-0.002, lon=0.0, heading=180.0, date="2023-04")]
        bwd_end: list[Panorama] = []

        responses = [seed, fwd1, fwd_end, bwd1, bwd2, bwd_end]
        search_calls: list[Tuple[float, float]] = []

        def fake_search(lat, lon):
            search_calls.append((lat, lon))
            idx = len(search_calls) - 1
            return responses[idx] if idx < len(responses) else []

        monkeypatch.setattr(main, "search_panoramas", fake_search)
        monkeypatch.setattr(main, "get_panorama", lambda **_kwargs: DummyImage())

        added = main.fetch_random_sequence_panoramas(
            target_new=10,
            max_searches=1,
            walk_enabled=True,
            walk_bidirectional=True,
            max_sequence_length=12,
            step_meters=8.0,
            max_step_distance=None,  # fixture builds candidates at unit-test-scale offsets
        )

        assert added == 4  # anchor + fwd1 + bwd1 + bwd2
        rows = list(main.csv.DictReader(info_file.open(encoding="utf-8")))
        assert [row["pano_id"] for row in rows] == ["anchor", "fwd1", "bwd1", "bwd2"]
        # First walk goes north (positive lat), backward walk goes south (negative lat).
        fwd_step = search_calls[1]
        bwd_step = search_calls[3]
        assert fwd_step[0] > 0, search_calls
        assert bwd_step[0] < 0, search_calls

    def test_creates_output_dirs_when_called_directly(self, tmp_path, monkeypatch):
        source_dir = tmp_path / "images" / "pano"
        input_dir = tmp_path / "temp" / "train_A"
        output_dir = tmp_path / "temp" / "train_B"
        label_dir = tmp_path / "temp" / "train_cond"
        source_dir.mkdir(parents=True)
        (source_dir / "a.png").write_bytes(b"a")
        (source_dir / "b.png").write_bytes(b"b")
        metadata_path = tmp_path / "info.csv"
        metadata_path.write_text(
            "pano_id,lat,lon,heading,pitch,roll,date\n"
            "a,1.0,2.0,0.0,0.0,0.0,2020-01\n"
            "b,1.0,2.0,90.0,0.0,0.0,2020-02\n",
            encoding="utf-8",
        )

        monkeypatch.setattr(training_pairs_module, "SOURCE_DIR", source_dir)
        monkeypatch.setattr(training_pairs_module, "INPUT_DIR", input_dir)
        monkeypatch.setattr(training_pairs_module, "OUTPUT_DIR", output_dir)
        monkeypatch.setattr(training_pairs_module, "LABEL_DIR", label_dir)
        # Legacy CSV (no search_point_id column) → every record falls back to
        # "unknown", which the new default `same_sequence_and_distance` mode
        # excludes by design. Force the legacy distance-only selector here so
        # the test stays focused on output dir creation, not pair filtering.
        legacy_selector = training_pairs_module.AllPairsWithinDistance(
            training_pairs_module.SquaredDegreeDistance(training_pairs_module.DISTANCE_THRESHOLD),
        )
    
        count = training_pairs_module.process_data(metadata_path, pair_selector=legacy_selector)

        assert count == 2
        assert (input_dir / "int00000.png").read_bytes() == b"a"
        assert (output_dir / "out00000.png").read_bytes() == b"b"
        assert (label_dir / "ins00000.txt").exists()

    def test_build_training_pairs_primary_entrypoint(self, tmp_path):
        source_dir = tmp_path / "images" / "pano"
        input_dir = tmp_path / "temp" / "train_A"
        output_dir = tmp_path / "temp" / "train_B"
        label_dir = tmp_path / "temp" / "train_cond"
        source_dir.mkdir(parents=True)
        (source_dir / "a.png").write_bytes(b"a")
        (source_dir / "b.png").write_bytes(b"b")
        metadata_path = tmp_path / "info.csv"
        metadata_path.write_text(
            "pano_id,lat,lon,heading,pitch,roll,date\n"
            "a,1.0,2.0,0.0,0.0,0.0,2020-01\n"
            "b,1.0,2.0,90.0,0.0,0.0,2020-02\n",
            encoding="utf-8",
        )
        writer = training_pairs_module.CopyBidirectionalSampleWriter(
            source_dir=source_dir,
            input_dir=input_dir,
            output_dir=output_dir,
            label_dir=label_dir,
            prefix_int="int",
            prefix_out="out",
            prefix_ins="ins",
        )
        # Legacy CSV (no search_point_id column) → every record falls back to
        # "unknown", which the new default `same_sequence_and_distance` mode
        # excludes by design. Force the legacy distance-only selector here so
        # the test stays focused on the primary-entrypoint wiring rather than
        # on pair-selector behaviour.
        legacy_selector = training_pairs_module.AllPairsWithinDistance(
            training_pairs_module.SquaredDegreeDistance(training_pairs_module.DISTANCE_THRESHOLD),
        )

        count = training_pairs_module.build_training_pairs(
            metadata_path, pair_selector=legacy_selector, sample_writer=writer,
        )

        assert count == 2
        assert (input_dir / "int00000.png").read_bytes() == b"a"
        assert (output_dir / "out00000.png").read_bytes() == b"b"


class TestSameSequencePairSelector:
    """Sequence-aware training pair selection."""

    def _record(self, pano_id: str, lat: float, lon: float, search_point_id: str = "seqA") -> "training_pairs_module.PanoramaRecord":
        return training_pairs_module.PanoramaRecord(
            pano_id=pano_id, lat=lat, lon=lon, search_point_id=search_point_id,
        )

    def test_same_sequence_yields_only_intra_group_pairs(self):
        records = [
            self._record("a1", 0.0, 0.0, search_point_id="seqA"),
            self._record("a2", 0.0, 0.0001, search_point_id="seqA"),
            self._record("b1", 10.0, 10.0, search_point_id="seqB"),
            self._record("b2", 10.0, 10.0001, search_point_id="seqB"),
            self._record("legacy", 5.0, 5.0, search_point_id="unknown"),
        ]
        selector = training_pairs_module.SameSequencePairSelector()
        pairs = list(selector.select(records))

        ids = {(p[0].pano_id, p[1].pano_id) for p in pairs}
        # No cross-sequence pairs (a*-b*) and no legacy pairs anywhere.
        assert ("a1", "a2") in ids
        assert ("b1", "b2") in ids
        assert not any({"a1", "a2"} & {p[0].pano_id, p[1].pano_id} == {p[0].pano_id, p[1].pano_id}
                       and {p[0].pano_id, p[1].pano_id} & {"b1", "b2"} for p in pairs)
        assert not any("legacy" in (a.pano_id, b.pano_id) for a, b in pairs)

    def test_same_sequence_skips_singletons(self):
        records = [
            self._record("solo", 0.0, 0.0, search_point_id="lonely"),
            self._record("a1", 1.0, 1.0, search_point_id="seqA"),
            self._record("a2", 1.0, 1.0001, search_point_id="seqA"),
        ]
        selector = training_pairs_module.SameSequencePairSelector()
        pairs = list(selector.select(records))

        assert len(pairs) == 1
        assert {pairs[0][0].pano_id, pairs[0][1].pano_id} == {"a1", "a2"}

    def test_same_sequence_with_distance_filter_drops_far_pairs(self):
        records = [
            self._record("near1", 0.0, 0.0, search_point_id="seqA"),
            self._record("near2", 0.0, 1e-6, search_point_id="seqA"),
            self._record("far", 10.0, 10.0, search_point_id="seqA"),
        ]
        metric = training_pairs_module.SquaredDegreeDistance(1e-8)
        selector = training_pairs_module.SameSequencePairSelector(distance_metric=metric)
        pairs = list(selector.select(records))

        assert len(pairs) == 1
        assert {pairs[0][0].pano_id, pairs[0][1].pano_id} == {"near1", "near2"}

    def test_make_pair_selector_dispatches_modes(self):
        metric = training_pairs_module.SquaredDegreeDistance(1.0)

        all_within = training_pairs_module.make_pair_selector("all_within_distance", metric)
        same_seq = training_pairs_module.make_pair_selector("same_sequence", metric)
        same_seq_dist = training_pairs_module.make_pair_selector("same_sequence_and_distance", metric)

        assert isinstance(all_within, training_pairs_module.AllPairsWithinDistance)
        assert isinstance(same_seq, training_pairs_module.SameSequencePairSelector)
        assert same_seq.distance_metric is None
        assert isinstance(same_seq_dist, training_pairs_module.SameSequencePairSelector)
        assert same_seq_dist.distance_metric is metric

    def test_make_pair_selector_rejects_unknown_mode(self):
        metric = training_pairs_module.SquaredDegreeDistance(1.0)
        with pytest.raises(ValueError, match="Unknown pair_selector_mode"):
            training_pairs_module.make_pair_selector("bogus", metric)

    def test_load_records_round_trips_search_point_id(self, tmp_path):
        metadata_path = tmp_path / "info.csv"
        metadata_path.write_text(
            "pano_id,lat,lon,heading,pitch,roll,date,search_point,search_point_id\n"
            "a,1.0,2.0,90.0,0.0,0.0,2023-04,,anchor\n"
            "legacy,3.0,4.0,90.0,0.0,0.0,2020-01,,\n",
            encoding="utf-8",
        )
        records = training_pairs_module.load_records(metadata_path)
        by_id = {r.pano_id: r for r in records}
        assert by_id["a"].search_point_id == "anchor"
        assert by_id["legacy"].search_point_id == training_pairs_module.LEGACY_SEARCH_POINT_ID

    def test_load_records_parses_step_index(self, tmp_path):
        """step_index must round-trip: 0 anchor / +N forward / -N backward / blank legacy."""
        metadata_path = tmp_path / "info.csv"
        metadata_path.write_text(
            "pano_id,lat,lon,heading,pitch,roll,date,search_point,search_point_id,step_index\n"
            "anchor,1.0,2.0,90.0,0.0,0.0,2023-04,,seqA,0\n"
            "fwd2,1.0001,2.0,90.0,0.0,0.0,2023-04,,seqA,2\n"
            "bwd1,0.9999,2.0,90.0,0.0,0.0,2023-04,,seqA,-1\n"
            "legacy,3.0,4.0,90.0,0.0,0.0,2020-01,,,\n",
            encoding="utf-8",
        )
        by_id = {r.pano_id: r for r in training_pairs_module.load_records(metadata_path)}
        assert by_id["anchor"].step_index == 0
        assert by_id["fwd2"].step_index == 2
        assert by_id["bwd1"].step_index == -1
        assert by_id["legacy"].step_index is None

    def test_build_training_pairs_honors_pair_selector_mode_config(self, tmp_path, monkeypatch):
        """Config dispatch: same_sequence mode skips cross-sequence pairs end-to-end."""
        source_dir = tmp_path / "images" / "pano"
        input_dir = tmp_path / "temp" / "train_A"
        output_dir = tmp_path / "temp" / "train_B"
        label_dir = tmp_path / "temp" / "train_cond"
        source_dir.mkdir(parents=True)
        for name in ("a1", "a2", "b1"):
            (source_dir / f"{name}.png").write_bytes(name.encode())
        metadata_path = source_dir / "info.csv"
        metadata_path.write_text(
            "pano_id,lat,lon,heading,pitch,roll,date,search_point,search_point_id\n"
            "a1,1.0,2.0,90.0,0.0,0.0,2023-04,,seqA\n"
            "a2,1.0,2.0,90.0,0.0,0.0,2023-04,,seqA\n"
            "b1,1.0,2.0,90.0,0.0,0.0,2020-01,,unknown\n",
            encoding="utf-8",
        )

        # Force config to same_sequence; legacy/unknown rows must not pair.
        monkeypatch.setitem(training_pairs_module._cfg, "pair_selector_mode", "same_sequence")
        writer = training_pairs_module.CopyBidirectionalSampleWriter(
            source_dir=source_dir,
            input_dir=input_dir,
            output_dir=output_dir,
            label_dir=label_dir,
            prefix_int="int",
            prefix_out="out",
            prefix_ins="ins",
        )

        count = training_pairs_module.build_training_pairs(metadata_path, sample_writer=writer)

        # Only one sequence pair (a1, a2) → 2 samples (A→B and B→A).
        assert count == 2
        written = sorted(p.name for p in input_dir.iterdir())
        assert written == ["int00000.png", "int00001.png"]


class TestQualityDatasetBuilder:
    def test_select_diverse_candidates_prefers_distinct_years(self):
        candidates = [
            quality_dataset.Candidate("a", 1.0, 2.0, Panorama(pano_id="p1", lat=1, lon=2, heading=0, date="2020-01")),
            quality_dataset.Candidate("a", 1.0, 2.0, Panorama(pano_id="p2", lat=1, lon=2, heading=0, date="2021-01")),
            quality_dataset.Candidate("a", 1.0, 2.0, Panorama(pano_id="p3", lat=1, lon=2, heading=0, date="2020-02")),
        ]

        selected = quality_dataset.select_diverse_candidates(candidates, sample_count=2)

        assert {candidate.year for candidate in selected} == {"2020", "2021"}

    def test_write_dataset_records_quality_metrics_without_network(self, tmp_path, monkeypatch):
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


# ─── download_by_pano_id ─────────────────────────────────────────────────────

class FakeDownloader:
    def __init__(self, tiles):
        self.tiles = tiles

    def iter_tiles(self, pano_id, zoom, session, cols=None, rows=None):
        yield from self.tiles

class TestDownloadByPanoId:
    def test_saves_to_default_images_dir(self, tmp_path, monkeypatch):
        """download_by_pano_id saves PNG to config images_dir when output_dir is None."""
        images_dir = tmp_path / "images" / "pano"
        img = Image.new("RGB", (512, 512), color=(255, 0, 0))

        monkeypatch.setitem(download_module._cfg, "output_dir", str(images_dir))
        monkeypatch.setattr("panorama.download.get_downloader", lambda: FakeDownloader([Tile(x=0, y=0, image=img)]))
        monkeypatch.setattr("panorama.download.get_session", lambda: object())
        monkeypatch.setattr("panorama.download.log", __import__("logging").getLogger())

        result = download_by_pano_id("test_pano_001", zoom=1, output_dir=None)

        assert result is not None
        assert isinstance(result.size, tuple)
        assert (images_dir / "test_pano_001.png").exists()

    def test_default_relative_output_dir_resolves_from_images_root(self, tmp_path, monkeypatch):
        img = Image.new("RGB", (512, 512), color=(255, 0, 0))

        monkeypatch.setattr(config_module, "PROJECT_ROOT", tmp_path)
        monkeypatch.setitem(download_module._cfg, "images_root", "images")
        monkeypatch.setitem(download_module._cfg, "output_dir", "relative/pano")
        monkeypatch.setattr("panorama.download.get_downloader", lambda: FakeDownloader([Tile(x=0, y=0, image=img)]))
        monkeypatch.setattr("panorama.download.get_session", lambda: object())
        monkeypatch.setattr("panorama.download.log", __import__("logging").getLogger())

        download_by_pano_id("relative_test", zoom=1, output_dir=None)

        assert (tmp_path / "images" / "relative" / "pano" / "relative_test.png").exists()

    def test_default_output_dir_can_use_custom_images_root(self, tmp_path, monkeypatch):
        img = Image.new("RGB", (512, 512), color=(255, 0, 0))
        external_root = tmp_path / "external_images"

        monkeypatch.setitem(download_module._cfg, "images_root", str(external_root))
        monkeypatch.setitem(download_module._cfg, "output_dir", "pano")
        monkeypatch.setattr("panorama.download.get_downloader", lambda: FakeDownloader([Tile(x=0, y=0, image=img)]))
        monkeypatch.setattr("panorama.download.get_session", lambda: object())
        monkeypatch.setattr("panorama.download.log", __import__("logging").getLogger())

        download_by_pano_id("custom_root_test", zoom=1, output_dir=None)

        assert (external_root / "pano" / "custom_root_test.png").exists()

    def test_saves_to_custom_output_dir(self, tmp_path, monkeypatch):
        """download_by_pano_id saves PNG to the specified output_dir."""
        out_dir = tmp_path / "custom_output"
        out_dir.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", (512, 512), color=(0, 255, 0))

        monkeypatch.setattr("panorama.download.get_downloader", lambda: FakeDownloader([Tile(x=0, y=0, image=img)]))
        monkeypatch.setattr("panorama.download.get_session", lambda: object())
        monkeypatch.setattr("panorama.download.log", __import__("logging").getLogger())

        result = download_by_pano_id("custom_pano_999", zoom=1, output_dir=out_dir)

        assert result is not None
        expected_path = out_dir / "custom_pano_999.png"
        assert expected_path.exists(), f"Expected {expected_path} to exist"
        assert expected_path.read_bytes() != b""

    def test_zoom_1_produces_correct_tile_count(self, tmp_path, monkeypatch):
        """zoom=1 → 4 tiles wide × 2 tiles tall = 8 tiles total."""
        tiles = []

        class CountingDownloader:
            def iter_tiles(self, pano_id, zoom, session):
                nonlocal tiles
                w, h = get_width_and_height_from_zoom(zoom)
                for x in range(w):
                    for y in range(h):
                        tiles.append((x, y))
                        img = Image.new("RGB", (512, 512), color=(0, 0, 255))
                        yield Tile(x=x, y=y, image=img)

        monkeypatch.setattr("panorama.download.get_downloader", lambda: CountingDownloader())
        monkeypatch.setattr("panorama.download.get_session", lambda: object())
        monkeypatch.setattr("panorama.download.log", __import__("logging").getLogger())

        download_by_pano_id("zoom_test", zoom=1, output_dir=tmp_path / "zoom1")

        assert len(tiles) == 8, f"Expected 8 tiles for zoom=1, got {len(tiles)}"
        assert tiles == [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1)]

    def test_zoom_3_produces_correct_tile_count(self, tmp_path, monkeypatch):
        """zoom=3 → 16 tiles wide × 8 tiles tall = 128 tiles total."""
        tiles_received = []

        class CountingDownloader:
            def iter_tiles(self, pano_id, zoom, session):
                nonlocal tiles_received
                w, h = get_width_and_height_from_zoom(zoom)
                for x in range(w):
                    for y in range(h):
                        tiles_received.append((x, y))
                        img = Image.new("RGB", (512, 512), color=(128, 128, 128))
                        yield Tile(x=x, y=y, image=img)

        monkeypatch.setattr("panorama.download.get_downloader", lambda: CountingDownloader())
        monkeypatch.setattr("panorama.download.get_session", lambda: object())
        monkeypatch.setattr("panorama.download.log", __import__("logging").getLogger())

        download_by_pano_id("zoom3_test", zoom=3, output_dir=tmp_path / "zoom3")

        assert len(tiles_received) == 128, f"Expected 128 tiles for zoom=3, got {len(tiles_received)}"

    def test_raises_pano_download_error_on_tile_failure(self, tmp_path, monkeypatch):
        """Downloader errors must propagate as PanoDownloadError."""
        class FailingDownloader:
            def iter_tiles(self, pano_id, zoom, session):
                raise PanoDownloadError("simulated tile failure")

        monkeypatch.setattr("panorama.download.get_downloader", lambda: FailingDownloader())
        monkeypatch.setattr("panorama.download.get_session", lambda: object())
        monkeypatch.setattr("panorama.download.log", __import__("logging").getLogger())

        with pytest.raises(PanoDownloadError, match="simulated tile failure"):
            download_by_pano_id("fail_test", zoom=1, output_dir=tmp_path / "fail")

    def test_returns_pil_image(self, tmp_path, monkeypatch):
        """download_by_pano_id must return a PIL Image."""
        img = Image.new("RGB", (512, 512), color=(255, 128, 0))

        monkeypatch.setattr("panorama.download.get_downloader", lambda: FakeDownloader([Tile(x=0, y=0, image=img)]))
        monkeypatch.setattr("panorama.download.get_session", lambda: object())
        monkeypatch.setattr("panorama.download.log", __import__("logging").getLogger())

        result = download_by_pano_id("pil_test", zoom=1, output_dir=tmp_path / "pil")

        assert isinstance(result, Image.Image)


class TestGetPanorama:
    def test_raises_when_no_tiles_downloaded(self, monkeypatch):
        pano = Panorama(
            pano_id="empty",
            lat=25.0,
            lon=121.5,
            heading=0.0,
            scale=[[[512, 1024]], [[512, 1024]]],
            tile=[512, 512],
        )

        monkeypatch.setattr("panorama.download.get_downloader", lambda api_key=None: FakeDownloader([]))
        monkeypatch.setattr("panorama.download.get_session", lambda: object())

        with pytest.raises(PanoDownloadError, match="No tiles downloaded"):
            get_panorama(pano=pano, zoom=1)
