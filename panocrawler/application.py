"""Application facade shared by CLI workflows and sequence pipelines."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import requests
import yaml

from panorama.config import CONFIG_PATH, PROJECT_ROOT
from panorama.download import get_session
from panorama.official_streetview import OfficialMetadataCache, OfficialStreetViewClient, StreetViewMetadata
from panorama.search import Panorama
from panorama.quota import QuotaController

from panocrawler.core.models import DownloadResult
from panocrawler.core.storage import MetadataRepository
from panocrawler.pipeline.download import DownloadPipeline, create_download_context


class PanoCrawlerApplication:
    def __init__(
        self,
        config: Mapping[str, Any],
        repository: MetadataRepository,
        client: OfficialStreetViewClient,
        session: requests.Session,
        download_pipeline: DownloadPipeline | None = None,
    ):
        self.config = dict(config)
        self.repository = repository
        self.client = client
        self.session = session
        self.download_pipeline = download_pipeline or DownloadPipeline()

    def find_nearest(self, location: tuple[float, float], radius: int | None = None) -> Panorama | None:
        radius = int(radius or self.config.get("streetview_search_radius", 50))
        pano_id = self.client.find_pano_ids([location], radius=radius)[0]
        return None if not pano_id else Panorama.from_official_metadata(self.client.get_metadata(pano_id))

    def get_metadata(self, pano_id: str) -> StreetViewMetadata:
        return self.client.get_metadata(pano_id)

    def download(
        self,
        *,
        location: tuple[float, float] | None = None,
        pano_id: str | None = None,
        panorama: Panorama | None = None,
        metadata: StreetViewMetadata | None = None,
        attributes: Mapping[str, object] | None = None,
        zoom: int | None = None,
    ) -> DownloadResult:
        context = create_download_context(
            config=self.config,
            repository=self.repository,
            client=self.client,
            session=self.session,
            location=location,
            pano_id=pano_id,
            panorama=panorama,
            metadata=metadata,
            zoom=zoom,
            attributes=attributes,
        )
        return self.download_pipeline.run(context)


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    path = Path(config_path or CONFIG_PATH)
    with path.open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"configuration must be a YAML mapping: {path}")
    return loaded


def resolve_dataset_path(config: Mapping[str, Any], value: str | Path) -> Path:
    """Resolve a dataset-relative path without consulting module-global config."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == "images":
        path = Path(*path.parts[1:]) if len(path.parts) > 1 else Path()
    root_value = os.getenv("PANOCRAWLER_IMAGES_ROOT") or config.get("images_root", "images")
    root = Path(root_value).expanduser()
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    return root / path


def create_application(
    config_path: Path | str | None = None,
    *,
    config: Mapping[str, Any] | None = None,
    repository: MetadataRepository | None = None,
    client: OfficialStreetViewClient | None = None,
    session: requests.Session | None = None,
) -> PanoCrawlerApplication:
    values = dict(load_config(config_path) if config is None else config)
    repository = repository or MetadataRepository(
        resolve_dataset_path(values, values.get("images_dir", "pano")),
        resolve_dataset_path(values, values.get("metadata_path", "info.csv")),
        extra_fields=list(values.get("metadata_extra_columns", ["search_point", "search_point_id", "step_index"])),
    )
    repository.initialize()
    if client is None:
        client = create_official_client(values)
    return PanoCrawlerApplication(
        values,
        repository,
        client,
        session or get_session(),
    )


def resolve_project_config_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def create_official_client(config: Mapping[str, Any]) -> OfficialStreetViewClient:
    daily_quota = int(config.get("google_api_daily_quota", 15000))
    quota = QuotaController(
        usage_path=resolve_project_config_path(
            config.get("google_api_usage_path", "runtime/google_api_usage.json")
        ),
        daily_quota=daily_quota,
        soft_limit=int(config.get("google_api_daily_soft_limit", min(daily_quota, 13500))),
        enabled=bool(config.get("google_api_quota_tracking_enabled", True)),
    )
    return OfficialStreetViewClient(
        timeout=float(config.get("tile_timeout", 20)),
        cache=OfficialMetadataCache(
            resolve_project_config_path(
                config.get("official_metadata_cache_path", "runtime/official_streetview_metadata.json")
            )
        ),
        quota=quota,
    )
