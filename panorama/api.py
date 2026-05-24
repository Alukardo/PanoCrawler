from io import BytesIO
from typing import Dict, Tuple, Union, Optional

import requests
from PIL import Image
from pydantic import BaseModel


class Location(BaseModel):
    lat: float
    lng: float


class MetaData(BaseModel):
    date: Optional[str]  # API may return null
    location: Location
    pano_id: str


def get_panorama_meta(pano_id: str, api_key: str) -> MetaData:
    """
    Returns a panorama's metadata by pano_id.

    Quota: Google policy can change; callers that need project-level soft-limit
    accounting should use cached_get_panorama_meta().

    Endpoint documented at:
    https://developers.google.com/maps/documentation/streetview/metadata
    """
    url = (
        "https://maps.googleapis.com/maps/api/streetview/metadata"
        f"?pano={pano_id}&key={api_key}"
    )
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    if data.get("status") != "OK":
        raise ValueError(f"API error: {data.get('status')} — {data.get('error_message', '')}")
    return MetaData(**data)


def get_location_meta(location: Tuple[float, float], api_key: str) -> MetaData:
    """
    Returns a panorama's metadata for a given GPS coordinate.

    Quota: Google policy can change; callers that need project-level soft-limit
    accounting should reserve/track metadata requests before calling this.

    Endpoint documented at:
    https://developers.google.com/maps/documentation/streetview/metadata

    Args:
        location: Tuple of (latitude, longitude).
        api_key: Google API key.
    """
    url = (
        "https://maps.googleapis.com/maps/api/streetview/metadata"
        f"?location={location[0]},{location[1]}&key={api_key}"
    )
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    if data.get("status") != "OK":
        raise ValueError(f"API error: {data.get('status')} — {data.get('error_message', '')}")
    return MetaData(**data)


def get_streetview(
    pano_id: str,
    api_key: str,
    width: int = 640,
    height: int = 640,
    heading: int = 0,
    fov: int = 120,
    pitch: int = 0,
) -> Image.Image:
    """
    Get a non-panorama image using the official API.

    You can find instructions to obtain an API key here:
    https://developers.google.com/maps/documentation/streetview/

    Args:
        pano_id: The panorama id.
        heading: The heading of the photo. Each photo is taken with a 360
            camera. You need to specify a direction in degrees as the photo
            will only cover a partial region of the panorama. The recommended
            headings to use are 0, 90, 180, or 270.
        api_key: Your API key.
        width: Image width (max 640 for non-premium downloads).
        height: Image height (max 640 for non-premium downloads).
        fov: Image field-of-view.
        pitch: Image pitch.
    """
    url = "https://maps.googleapis.com/maps/api/streetview"
    params: Dict[str, Union[str, int]] = {
        "size": "%dx%d" % (width, height),
        "fov": fov,
        "pitch": pitch,
        "heading": heading,
        "pano": pano_id,
        "key": api_key,
    }

    response = requests.get(url, params=params, stream=True, timeout=15)
    response.raise_for_status()
    img = Image.open(BytesIO(response.content))
    return img
