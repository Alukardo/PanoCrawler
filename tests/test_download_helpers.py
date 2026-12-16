from __future__ import annotations

import logging

import pytest
from PIL import Image

import panorama.config as config_module
import panorama.download as download_module
from panorama.download import (
    PanoDownloadError,
    Tile,
    download_by_pano_id,
    get_panorama,
    get_width_and_height_from_zoom,
)
from panorama.search import Panorama


class FakeDownloader:
    def __init__(self, tiles):
        self.tiles = tiles

    def iter_tiles(self, pano_id, zoom, session, cols=None, rows=None):
        yield from self.tiles


class TestDownloadByPanoId:
    def _patch(self, monkeypatch, downloader):
        monkeypatch.setattr("panorama.download.get_downloader", lambda: downloader)
        monkeypatch.setattr("panorama.download.get_session", lambda: object())
        monkeypatch.setattr("panorama.download.log", logging.getLogger())

    def test_saves_to_default_images_dir(self, tmp_path, monkeypatch):
        images_dir = tmp_path / "images" / "pano"
        image = Image.new("RGB", (512, 512), color=(255, 0, 0))
        monkeypatch.setitem(download_module._cfg, "output_dir", str(images_dir))
        self._patch(monkeypatch, FakeDownloader([Tile(0, 0, image)]))
        result = download_by_pano_id("test_pano_001", zoom=1)
        assert isinstance(result.size, tuple)
        assert (images_dir / "test_pano_001.png").exists()

    def test_default_relative_output_dir_resolves_from_images_root(self, tmp_path, monkeypatch):
        image = Image.new("RGB", (512, 512), color=(255, 0, 0))
        monkeypatch.setattr(config_module, "PROJECT_ROOT", tmp_path)
        monkeypatch.setitem(download_module._cfg, "images_root", "images")
        monkeypatch.setitem(download_module._cfg, "output_dir", "relative/pano")
        self._patch(monkeypatch, FakeDownloader([Tile(0, 0, image)]))
        download_by_pano_id("relative_test", zoom=1)
        assert (tmp_path / "images" / "relative" / "pano" / "relative_test.png").exists()

    def test_default_output_dir_can_use_custom_images_root(self, tmp_path, monkeypatch):
        image = Image.new("RGB", (512, 512), color=(255, 0, 0))
        external_root = tmp_path / "external_images"
        monkeypatch.setitem(download_module._cfg, "images_root", str(external_root))
        monkeypatch.setitem(download_module._cfg, "output_dir", "pano")
        self._patch(monkeypatch, FakeDownloader([Tile(0, 0, image)]))
        download_by_pano_id("custom_root_test", zoom=1)
        assert (external_root / "pano" / "custom_root_test.png").exists()

    def test_saves_to_custom_output_dir(self, tmp_path, monkeypatch):
        output_dir = tmp_path / "custom_output"
        image = Image.new("RGB", (512, 512), color=(0, 255, 0))
        self._patch(monkeypatch, FakeDownloader([Tile(0, 0, image)]))
        result = download_by_pano_id("custom_pano_999", zoom=1, output_dir=output_dir)
        expected = output_dir / "custom_pano_999.png"
        assert result is not None
        assert expected.exists()
        assert expected.read_bytes()

    def test_zoom_1_produces_correct_tile_count(self, tmp_path, monkeypatch):
        tiles = []

        class CountingDownloader:
            def iter_tiles(self, pano_id, zoom, session):
                width, height = get_width_and_height_from_zoom(zoom)
                for x in range(width):
                    for y in range(height):
                        tiles.append((x, y))
                        yield Tile(x, y, Image.new("RGB", (512, 512), color=(0, 0, 255)))

        self._patch(monkeypatch, CountingDownloader())
        download_by_pano_id("zoom_test", zoom=1, output_dir=tmp_path / "zoom1")
        assert tiles == [
            (0, 0), (0, 1), (1, 0), (1, 1),
            (2, 0), (2, 1), (3, 0), (3, 1),
        ]

    def test_zoom_3_produces_correct_tile_count(self, tmp_path, monkeypatch):
        tiles = []

        class CountingDownloader:
            def iter_tiles(self, pano_id, zoom, session):
                width, height = get_width_and_height_from_zoom(zoom)
                for x in range(width):
                    for y in range(height):
                        tiles.append((x, y))
                        yield Tile(x, y, Image.new("RGB", (512, 512), color=(128, 128, 128)))

        self._patch(monkeypatch, CountingDownloader())
        download_by_pano_id("zoom3_test", zoom=3, output_dir=tmp_path / "zoom3")
        assert len(tiles) == 128

    def test_raises_pano_download_error_on_tile_failure(self, tmp_path, monkeypatch):
        class FailingDownloader:
            def iter_tiles(self, pano_id, zoom, session):
                raise PanoDownloadError("simulated tile failure")

        self._patch(monkeypatch, FailingDownloader())
        with pytest.raises(PanoDownloadError, match="simulated tile failure"):
            download_by_pano_id("fail_test", zoom=1, output_dir=tmp_path / "fail")

    def test_returns_pil_image(self, tmp_path, monkeypatch):
        image = Image.new("RGB", (512, 512), color=(255, 128, 0))
        self._patch(monkeypatch, FakeDownloader([Tile(0, 0, image)]))
        result = download_by_pano_id("pil_test", zoom=1, output_dir=tmp_path / "pil")
        assert isinstance(result, Image.Image)


def test_get_panorama_raises_when_no_tiles_downloaded(monkeypatch):
    panorama = Panorama(
        pano_id="empty",
        lat=25.0,
        lon=121.5,
        heading=0.0,
        image_width=1024,
        image_height=512,
        max_zoom=1,
        tile=[512, 512],
    )
    monkeypatch.setattr("panorama.download.get_downloader", lambda api_key=None: FakeDownloader([]))
    monkeypatch.setattr("panorama.download.get_session", lambda: object())
    with pytest.raises(PanoDownloadError, match="No tiles downloaded"):
        get_panorama(pano=panorama, zoom=1)
