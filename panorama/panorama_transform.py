from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np
from PIL import Image

from .config import cfg as _cfg

ORIENTATION_MODE_NONE = "none"
ORIENTATION_MODE_HEADING = "heading"
ORIENTATION_MODE_FULL = "full"
ORIENTATION_MODES = {ORIENTATION_MODE_NONE, ORIENTATION_MODE_HEADING, ORIENTATION_MODE_FULL}


def _as_bool(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off"}
    return bool(value)


def heading_shift_pixels(width: int, heading: float) -> int:
    if width <= 0:
        raise ValueError("width must be positive")
    return int((heading % 360) / 360.0 * width)


def horizontal_wrap_shift(image: Image.Image, shift_px: int) -> Image.Image:
    shift = shift_px % image.width
    if shift == 0:
        return image.copy()
    adjusted = Image.new(image.mode, image.size)
    left = image.crop((0, 0, shift, image.height))
    right = image.crop((shift, 0, image.width, image.height))
    adjusted.paste(right, (0, 0))
    adjusted.paste(left, (image.width - shift, 0))
    return adjusted


def metadata_pitch_delta_degrees(pitch: float | None) -> float:
    return 0.0 if pitch is None else float(pitch) - 90.0


def metadata_roll_delta_degrees(roll: float | None) -> float:
    if roll is None:
        return 0.0
    return ((float(roll) + 180.0) % 360.0) - 180.0


def _rotation_x(degrees: float) -> np.ndarray:
    radians = math.radians(degrees)
    c = math.cos(radians)
    s = math.sin(radians)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rotation_y(degrees: float) -> np.ndarray:
    radians = math.radians(degrees)
    c = math.cos(radians)
    s = math.sin(radians)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rotation_z(degrees: float) -> np.ndarray:
    radians = math.radians(degrees)
    c = math.cos(radians)
    s = math.sin(radians)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def orientation_rotation_matrix(
    *,
    heading: float = 0.0,
    pitch_delta: float = 0.0,
    roll_delta: float = 0.0,
) -> np.ndarray:
    return _rotation_y(heading) @ _rotation_x(pitch_delta) @ _rotation_z(roll_delta)


def _equirectangular_directions(width: int, height: int) -> np.ndarray:
    ys, xs = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    lon = ((xs + 0.5) / width) * 2.0 * math.pi - math.pi
    lat = math.pi / 2.0 - ((ys + 0.5) / height) * math.pi
    return np.stack(
        [
            np.cos(lat) * np.sin(lon),
            np.sin(lat),
            np.cos(lat) * np.cos(lon),
        ],
        axis=-1,
    )


def _directions_to_pixel_xy(directions: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    x = directions[..., 0]
    y = np.clip(directions[..., 1], -1.0, 1.0)
    z = directions[..., 2]
    lon = np.arctan2(x, z)
    lat = np.arcsin(y)
    src_x = ((lon + math.pi) / (2.0 * math.pi) * width) - 0.5
    src_y = ((math.pi / 2.0 - lat) / math.pi * height) - 0.5
    return src_x, np.clip(src_y, 0.0, height - 1.0)


def _sample_nearest(array: np.ndarray, src_x: np.ndarray, src_y: np.ndarray) -> np.ndarray:
    height, width = array.shape[:2]
    x_idx = np.rint(src_x).astype(int) % width
    y_idx = np.rint(src_y).astype(int).clip(0, height - 1)
    return array[y_idx, x_idx]


def _sample_bilinear(array: np.ndarray, src_x: np.ndarray, src_y: np.ndarray) -> np.ndarray:
    height, width = array.shape[:2]
    src_y = np.clip(src_y, 0.0, height - 1.0)
    x0 = np.floor(src_x).astype(int)
    y0 = np.floor(src_y).astype(int)
    x1 = x0 + 1
    y1 = np.minimum(y0 + 1, height - 1)
    wx = (src_x - x0)[..., None]
    wy = (src_y - y0)[..., None]
    top = (1.0 - wx) * array[y0, x0 % width] + wx * array[y0, x1 % width]
    bottom = (1.0 - wx) * array[y1, x0 % width] + wx * array[y1, x1 % width]
    return (1.0 - wy) * top + wy * bottom


def apply_orientation_adjustment(
    image: Image.Image,
    *,
    heading: float = 0.0,
    pitch_delta: float = 0.0,
    roll_delta: float = 0.0,
    resample: str = "bilinear",
) -> Image.Image:
    source = np.asarray(image.convert("RGB"), dtype=np.float32)
    height, width = source.shape[:2]
    directions = _equirectangular_directions(width, height)
    rotation = orientation_rotation_matrix(
        heading=heading,
        pitch_delta=pitch_delta,
        roll_delta=roll_delta,
    )
    src_x, src_y = _directions_to_pixel_xy(directions @ rotation.T, width, height)
    if resample == "nearest":
        sampled = _sample_nearest(source, src_x, src_y)
    elif resample == "bilinear":
        sampled = _sample_bilinear(source, src_x, src_y)
    else:
        raise ValueError("resample must be 'nearest' or 'bilinear'")
    return Image.fromarray(np.rint(np.clip(sampled, 0, 255)).astype(np.uint8))


def apply_metadata_orientation_adjustment(
    image: Image.Image,
    *,
    heading: float = 0.0,
    pitch: float | None = None,
    roll: float | None = None,
    resample: str = "bilinear",
) -> Image.Image:
    return apply_orientation_adjustment(
        image,
        heading=heading,
        pitch_delta=metadata_pitch_delta_degrees(pitch),
        roll_delta=metadata_roll_delta_degrees(roll),
        resample=resample,
    )


@dataclass(frozen=True)
class PanoramaAlignmentConfig:
    """Resolve alignment-related config into the requested orientation mode."""

    orientation_mode: str = ORIENTATION_MODE_HEADING

    def __post_init__(self) -> None:
        mode = str(self.orientation_mode).strip().lower()
        if mode not in ORIENTATION_MODES:
            raise ValueError(f"panorama orientation mode must be one of {sorted(ORIENTATION_MODES)}")
        object.__setattr__(self, "orientation_mode", mode)

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None = None) -> "PanoramaAlignmentConfig":
        config = _cfg if config is None else config
        if config.get("panorama_orientation_mode") is not None:
            mode = str(config.get("panorama_orientation_mode"))
        else:
            legacy_heading_enabled = _as_bool(
                config.get("panorama_heading_alignment_enabled"),
                default=True,
            )
            mode = ORIENTATION_MODE_HEADING if legacy_heading_enabled else ORIENTATION_MODE_NONE
        return cls(orientation_mode=mode)


@dataclass(frozen=True)
class PanoramaTransformer:
    orientation_mode: str = ORIENTATION_MODE_HEADING

    def __post_init__(self) -> None:
        mode = str(self.orientation_mode).strip().lower()
        if mode not in ORIENTATION_MODES:
            raise ValueError(f"panorama orientation mode must be one of {sorted(ORIENTATION_MODES)}")
        object.__setattr__(self, "orientation_mode", mode)

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None = None) -> "PanoramaTransformer":
        alignment = PanoramaAlignmentConfig.from_config(config)
        return cls(orientation_mode=alignment.orientation_mode)

    def apply_heading_adjustment(self, image: Image.Image, heading: float) -> Image.Image:
        return horizontal_wrap_shift(image, heading_shift_pixels(image.width, heading))

    def transform(
        self,
        image: Image.Image,
        *,
        heading: float = 0.0,
        pitch: float | None = None,
        roll: float | None = None,
    ) -> Image.Image:
        if self.orientation_mode == ORIENTATION_MODE_NONE:
            return image.copy()
        if self.orientation_mode == ORIENTATION_MODE_HEADING:
            return self.apply_heading_adjustment(image, heading)
        return apply_metadata_orientation_adjustment(
            image,
            heading=heading,
            pitch=pitch,
            roll=roll,
        )


def get_panorama_transformer(config: Mapping[str, Any] | None = None) -> PanoramaTransformer:
    return PanoramaTransformer.from_config(config)


def apply_heading_adjustment(image: Image.Image, heading: float) -> Image.Image:
    return horizontal_wrap_shift(image, heading_shift_pixels(image.width, heading))
