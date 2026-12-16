"""Official Google Maps Tiles API client for Street View discovery."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterable

import requests

from .config import cfg, resolve_project_path
from .quota import GoogleAPIQuotaExceededError, QuotaController, record_failed_request, reserve_request

SESSION_URL = "https://tile.googleapis.com/v1/createSession"
PANO_IDS_URL = "https://tile.googleapis.com/v1/streetview/panoIds"
METADATA_URL = "https://tile.googleapis.com/v1/streetview/metadata"
MAX_PANO_ID_LOCATIONS = 100


class OfficialStreetViewError(Exception):
    pass


def redact_error(value: object) -> str:
    return re.sub(r"([?&]key=)[^&\s]+", r"\1<redacted>", str(value))


@dataclass(frozen=True)
class StreetViewLink:
    pano_id: str
    heading: float


@dataclass(frozen=True)
class StreetViewMetadata:
    pano_id: str
    lat: float
    lon: float
    heading: float
    tilt: float
    roll: float
    date: str | None
    image_width: int
    image_height: int
    tile_width: int
    tile_height: int
    links: tuple[StreetViewLink, ...]
    copyright: str = ""
    report_problem_link: str = ""

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> "StreetViewMetadata":
        return cls(
            pano_id=str(data["panoId"]),
            lat=float(data["lat"]),
            lon=float(data["lng"]),
            heading=float(data.get("heading", 0.0)),
            tilt=float(data.get("tilt", 90.0)),
            roll=float(data.get("roll", 0.0)),
            date=str(data["date"]) if data.get("date") else None,
            image_width=int(data["imageWidth"]),
            image_height=int(data["imageHeight"]),
            tile_width=int(data.get("tileWidth", 512)),
            tile_height=int(data.get("tileHeight", 512)),
            links=tuple(
                StreetViewLink(str(item["panoId"]), float(item.get("heading", 0.0)))
                for item in data.get("links", [])
                if item.get("panoId")
            ),
            copyright=str(data.get("copyright", "")),
            report_problem_link=str(data.get("reportProblemLink", "")),
        )


class OfficialMetadataCache:
    def __init__(self, path: Path | None = None):
        self.path = path or resolve_project_path(
            cfg.get("official_metadata_cache_path", "runtime/official_streetview_metadata.json")
        )
        self._data: dict[str, dict[str, Any]] | None = None

    def _load(self) -> dict[str, dict[str, Any]]:
        if self._data is None:
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                self._data = loaded if isinstance(loaded, dict) else {}
            except (FileNotFoundError, json.JSONDecodeError, OSError):
                self._data = {}
        return self._data

    def get(self, pano_id: str) -> dict[str, Any] | None:
        entry = self._load().get(pano_id)
        return entry.get("metadata") if entry and isinstance(entry.get("metadata"), dict) else None

    def put(self, pano_id: str, metadata: dict[str, Any]) -> None:
        self._load()[pano_id] = {"cached_at": int(time.time()), "metadata": metadata}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            "w", encoding="utf-8", dir=self.path.parent, prefix=self.path.name, suffix=".tmp", delete=False
        ) as handle:
            json.dump(self._data, handle, ensure_ascii=True, separators=(",", ":"))
            temp_path = Path(handle.name)
        temp_path.replace(self.path)


class OfficialStreetViewClient:
    def __init__(
        self,
        api_key: str | None = None,
        *,
        timeout: float | None = None,
        http: requests.Session | None = None,
        cache: OfficialMetadataCache | None = None,
        quota: QuotaController | None = None,
    ):
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise OfficialStreetViewError("GOOGLE_API_KEY is not configured")
        self.timeout = float(timeout or cfg.get("tile_timeout", 20))
        self.http = http or requests.Session()
        self.cache = cache or OfficialMetadataCache()
        self.quota = quota
        self._token: str | None = None
        self._expiry = 0

    def session_token(self) -> str:
        if self._token and time.time() < self._expiry - 60:
            return self._token
        try:
            self._reserve_request("session_requests")
            response = self.http.post(
                SESSION_URL,
                params={"key": self.api_key},
                json={"mapType": "streetview", "language": "en-US", "region": "US"},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
            self._token = str(payload["session"])
            self._expiry = int(payload.get("expiry") or (time.time() + 3600))
            return self._token
        except GoogleAPIQuotaExceededError:
            raise
        except Exception as exc:
            self._record_failure("session_failures")
            raise OfficialStreetViewError(redact_error(exc)) from exc

    def find_pano_ids(
        self, locations: Iterable[tuple[float, float]], *, radius: int = 50
    ) -> list[str | None]:
        values = list(locations)
        if not 1 <= len(values) <= MAX_PANO_ID_LOCATIONS:
            raise ValueError("panoIds requires between 1 and 100 locations")
        try:
            self._reserve_request("search_requests")
            response = self._authorized_request(
                "post", PANO_IDS_URL,
                json={"locations": [{"lat": lat, "lng": lon} for lat, lon in values], "radius": radius},
            )
            response.raise_for_status()
            pano_ids = response.json().get("panoIds", [])
            return [str(value) if value else None for value in pano_ids]
        except GoogleAPIQuotaExceededError:
            raise
        except Exception as exc:
            self._record_failure("search_failures")
            raise OfficialStreetViewError(redact_error(exc)) from exc

    def get_metadata(self, pano_id: str, *, use_cache: bool = True) -> StreetViewMetadata:
        cached = self.cache.get(pano_id) if use_cache else None
        if cached is not None:
            return StreetViewMetadata.from_api(cached)
        try:
            self._reserve_request("metadata_requests")
            response = self._authorized_request("get", METADATA_URL, params={"panoId": pano_id})
            response.raise_for_status()
            payload = response.json()
            metadata = StreetViewMetadata.from_api(payload)
            self.cache.put(pano_id, payload)
            return metadata
        except GoogleAPIQuotaExceededError:
            raise
        except Exception as exc:
            self._record_failure("metadata_failures")
            raise OfficialStreetViewError(redact_error(exc)) from exc

    def _authorized_request(self, method: str, url: str, **kwargs):
        base_params = dict(kwargs.pop("params", {}))
        for attempt in range(2):
            params = {**base_params, "session": self.session_token(), "key": self.api_key}
            response = getattr(self.http, method)(url, params=params, timeout=self.timeout, **kwargs)
            if response.status_code == 429 and attempt == 0:
                time.sleep(min(float(response.headers.get("Retry-After", 1)), 30.0))
                continue
            if response.status_code in {401, 403} and attempt == 0:
                self._token = None
                self._expiry = 0
                continue
            return response
        return response

    def _reserve_request(self, category: str) -> None:
        (self.quota.reserve if self.quota else reserve_request)(category)

    def _record_failure(self, category: str) -> None:
        (self.quota.record_failure if self.quota else record_failed_request)(category)


_client: OfficialStreetViewClient | None = None


def get_official_client() -> OfficialStreetViewClient:
    global _client
    if _client is None:
        _client = OfficialStreetViewClient()
    return _client
