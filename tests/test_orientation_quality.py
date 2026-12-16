from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from panorama.panorama_transform import (
    PanoramaAlignmentConfig,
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
from panorama.quality import bottom_black_edge_ratio, build_quality_metrics, sharpness_score


class TestOrientationAndQuality:
    def _gradient_panorama(self, size=(16, 8)):
        image = Image.new("RGB", size)
        for y in range(size[1]):
            for x in range(size[0]):
                image.putpixel((x, y), ((x * 17) % 256, (y * 29) % 256, ((x + y) * 11) % 256))
        return image

    def test_bottom_black_edge_ratio_detects_bottom_bar(self):
        image = Image.new("RGB", (100, 50), color=(255, 255, 255))
        image.paste(Image.new("RGB", (100, 10), color=(0, 0, 0)), (0, 40))
        assert bottom_black_edge_ratio(image, threshold=15) == pytest.approx(0.2)

    def test_apply_heading_adjustment_wraps_by_expected_pixels(self):
        image = Image.new("RGB", (4, 1))
        for x, red in enumerate((10, 20, 30, 40)):
            image.putpixel((x, 0), (red, 0, 0))
        adjusted = apply_heading_adjustment(image, 180)
        assert heading_shift_pixels(4, 180) == 2
        assert [adjusted.getpixel((x, 0)) for x in range(4)] == [
            (30, 0, 0), (40, 0, 0), (10, 0, 0), (20, 0, 0)
        ]

    def test_panorama_transformer_none_mode_skips_orientation_adjustment(self):
        image = Image.new("RGB", (4, 1))
        for x, red in enumerate((10, 20, 30, 40)):
            image.putpixel((x, 0), (red, 0, 0))
        adjusted = PanoramaTransformer("none").transform(image, heading=180, pitch=95, roll=359)
        assert adjusted is not image
        assert np.array_equal(np.asarray(adjusted), np.asarray(image))

    def test_panorama_transformer_heading_mode_matches_heading_adjustment(self):
        image = self._gradient_panorama()
        adjusted = PanoramaTransformer("heading").transform(image, heading=90, pitch=95, roll=359)
        assert np.array_equal(np.asarray(adjusted), np.asarray(apply_heading_adjustment(image, 90)))

    def test_panorama_transformer_full_mode_matches_metadata_orientation_adjustment(self):
        image = self._gradient_panorama()
        adjusted = PanoramaTransformer("full").transform(image, heading=90, pitch=95, roll=359)
        expected = apply_metadata_orientation_adjustment(image, heading=90, pitch=95, roll=359)
        assert np.array_equal(np.asarray(adjusted), np.asarray(expected))

    def test_panorama_transformer_reads_orientation_mode_config(self):
        assert PanoramaTransformer.from_config({"panorama_orientation_mode": "full"}).orientation_mode == "full"

    def test_panorama_alignment_config_uses_orientation_mode_as_single_switch(self):
        assert PanoramaAlignmentConfig.from_config({"panorama_orientation_mode": "none"}).orientation_mode == "none"
        assert PanoramaAlignmentConfig.from_config({"panorama_orientation_mode": "full"}).orientation_mode == "full"

    def test_panorama_transformer_none_orientation_mode_disables_alignment(self):
        transformer = PanoramaTransformer.from_config({"panorama_orientation_mode": "none"})
        assert transformer.orientation_mode == "none"

    def test_panorama_transformer_keeps_legacy_heading_alignment_config(self):
        disabled = PanoramaTransformer.from_config({"panorama_heading_alignment_enabled": False})
        enabled = PanoramaTransformer.from_config({"panorama_heading_alignment_enabled": True})
        assert disabled.orientation_mode == "none"
        assert enabled.orientation_mode == "heading"

    def test_panorama_transformer_rejects_invalid_orientation_mode(self):
        with pytest.raises(ValueError, match="orientation mode"):
            PanoramaTransformer("pitch_only")

    def test_orientation_tools_are_exported_at_package_top_level(self):
        import panorama

        assert panorama.PanoramaAlignmentConfig is PanoramaAlignmentConfig
        assert panorama.PanoramaTransformer is PanoramaTransformer
        assert panorama.apply_heading_adjustment is apply_heading_adjustment
        assert panorama.apply_orientation_adjustment is apply_orientation_adjustment
        assert panorama.apply_metadata_orientation_adjustment is apply_metadata_orientation_adjustment
        assert panorama.heading_shift_pixels is heading_shift_pixels

    def test_metadata_pitch_and_roll_deltas_are_normalized(self):
        assert metadata_pitch_delta_degrees(None) == 0.0
        assert metadata_pitch_delta_degrees(90) == 0.0
        assert metadata_pitch_delta_degrees(95.5) == pytest.approx(5.5)
        assert metadata_roll_delta_degrees(None) == 0.0
        assert metadata_roll_delta_degrees(0) == 0.0
        assert metadata_roll_delta_degrees(359) == pytest.approx(-1.0)
        assert metadata_roll_delta_degrees(7) == pytest.approx(7.0)

    def test_orientation_rotation_matrix_is_valid_rotation(self):
        matrix = orientation_rotation_matrix(heading=35, pitch_delta=-4, roll_delta=3)
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-12)
        assert np.linalg.det(matrix) == pytest.approx(1.0)

    def test_orientation_adjustment_identity_preserves_pixels(self):
        image = self._gradient_panorama()
        adjusted = apply_orientation_adjustment(image, resample="nearest")
        assert np.array_equal(np.asarray(adjusted), np.asarray(image))

    @pytest.mark.parametrize("resample", ["nearest", "bilinear"])
    def test_orientation_adjustment_pure_heading_matches_wrap_shift(self, resample):
        image = self._gradient_panorama()
        adjusted = apply_orientation_adjustment(image, heading=90, resample=resample)
        expected = horizontal_wrap_shift(image, heading_shift_pixels(image.width, 90))
        assert np.array_equal(np.asarray(adjusted), np.asarray(expected))

    def test_orientation_adjustment_pitch_roll_is_nontrivial_and_keeps_size(self):
        image = self._gradient_panorama(size=(32, 16))
        adjusted = apply_orientation_adjustment(
            image, pitch_delta=5, roll_delta=-3, resample="bilinear"
        )
        assert adjusted.size == image.size
        assert not np.array_equal(np.asarray(adjusted), np.asarray(image))

    def test_metadata_orientation_adjustment_uses_pitch_and_roll_normalization(self):
        image = self._gradient_panorama()
        from_metadata = apply_metadata_orientation_adjustment(
            image, heading=90, pitch=95, roll=359, resample="nearest"
        )
        explicit = apply_orientation_adjustment(
            image, heading=90, pitch_delta=5, roll_delta=-1, resample="nearest"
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
            lambda: PanoramaTransformer("heading"),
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
