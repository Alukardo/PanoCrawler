"""Public result types for core panorama downloads."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from panorama.search import Panorama


class DownloadStatus(StrEnum):
    CREATED = "created"
    ALREADY_EXISTS = "already_exists"
    METADATA_REPAIRED = "metadata_repaired"
    IMAGE_SAVED_METADATA_FAILED = "image_saved_metadata_failed"
    FAILED = "failed"
    QUOTA_EXCEEDED = "quota_exceeded"


@dataclass(frozen=True)
class DownloadResult:
    status: DownloadStatus
    panorama: Panorama | None
    image_path: Path | None
    metadata_persisted: bool
    downloaded_tiles: int = 0
    failed_stage_id: str | None = None
    error: str | None = None
