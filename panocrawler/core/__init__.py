"""Core services that do not depend on pipelines or offline tools."""

from .models import DownloadResult, DownloadStatus
from .storage import MetadataRepository
from .coverage import CoverageCell, CoverageRegion, CoverageTracker

__all__ = [
    "CoverageCell",
    "CoverageRegion",
    "CoverageTracker",
    "DownloadResult",
    "DownloadStatus",
    "MetadataRepository",
]
