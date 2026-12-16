"""Official Street View panorama discovery and public Panorama model."""

from __future__ import annotations

import math
from typing import Optional

from pydantic import BaseModel

from .official_streetview import (
    OfficialStreetViewError,
    StreetViewMetadata,
    get_official_client,
)


class PanoramaSearchError(Exception):
    pass


def infer_max_zoom(
    image_width: int,
    image_height: int,
    tile_width: int,
    tile_height: int,
) -> int:
    """Infer the highest tile zoom represented by official panorama dimensions."""
    dimensions = (image_width, image_height, tile_width, tile_height)
    if min(dimensions) <= 0:
        raise ValueError(f"panorama and tile dimensions must be positive: {dimensions}")
    tile_span = max(image_width / tile_width, image_height / tile_height)
    return max(0, math.ceil(math.log2(tile_span)))


class Panorama(BaseModel):
    pano_id: str
    lat: float
    lon: float
    heading: float
    pitch: Optional[float] = None
    roll: Optional[float] = None
    date: Optional[str] = None
    image_width: int = 2048
    image_height: int = 1024
    tile_width: int = 512
    tile_height: int = 512
    max_zoom: int = 2
    tilt: Optional[float] = None

    @classmethod
    def from_official_metadata(cls, metadata: StreetViewMetadata) -> "Panorama":
        return cls(
            pano_id=metadata.pano_id,
            lat=metadata.lat,
            lon=metadata.lon,
            heading=metadata.heading,
            pitch=metadata.tilt,
            tilt=metadata.tilt,
            roll=metadata.roll,
            date=metadata.date,
            image_width=metadata.image_width,
            image_height=metadata.image_height,
            tile_width=metadata.tile_width,
            tile_height=metadata.tile_height,
            max_zoom=infer_max_zoom(
                metadata.image_width,
                metadata.image_height,
                metadata.tile_width,
                metadata.tile_height,
            ),
        )

    def save_to_file(self, file) -> None:
        row = [
            self.pano_id, self.lat, self.lon, self.heading,
            self.pitch if self.pitch is not None else "",
            self.roll if self.roll is not None else "",
            self.date or "", "", "unknown", "",
        ]
        try:
            file.writerow(row)
        except AttributeError:
            file.write(",".join(str(value) for value in row) + "\n")

    def get_canvas_size(self, zoom: int) -> tuple[int, int]:
        if not 0 <= zoom <= self.max_zoom:
            raise ValueError(f"Invalid zoom level {zoom}")
        divisor = 2 ** (self.max_zoom - zoom)
        return math.ceil(self.image_width / divisor), math.ceil(self.image_height / divisor)

    def get_zoom_resolutions(self) -> list[tuple[int, int]]:
        return [self.get_canvas_size(zoom) for zoom in range(self.max_zoom + 1)]


def search_panoramas(lat: float, lon: float, radius: int = 50) -> list[Panorama]:
    """Return the nearest official panorama for a coordinate."""
    try:
        client = get_official_client()
        pano_id = client.find_pano_ids([(lat, lon)], radius=radius)[0]
        if not pano_id:
            return []
        return [Panorama.from_official_metadata(client.get_metadata(pano_id))]
    except (OfficialStreetViewError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise PanoramaSearchError(str(exc)) from exc
