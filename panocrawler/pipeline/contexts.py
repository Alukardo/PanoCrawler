"""Typed mutable contexts passed through numbered pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import requests
from PIL import Image

from panorama.official_streetview import OfficialStreetViewClient, StreetViewMetadata
from panorama.search import Panorama
from panorama.sequence_graph import VerifiedEdge, VerifiedSequence

from panocrawler.core.models import DownloadStatus
from panocrawler.core.storage import MetadataRepository


@dataclass
class DownloadContext:
    config: Mapping[str, Any]
    repository: MetadataRepository
    client: OfficialStreetViewClient
    session: requests.Session
    location: tuple[float, float] | None = None
    pano_id: str | None = None
    panorama: Panorama | None = None
    metadata: StreetViewMetadata | None = None
    radius: int = 50
    zoom: int | None = None
    attributes: dict[str, object] = field(default_factory=dict)
    image_path: Path | None = None
    image_existed: bool = False
    metadata_existed: bool = False
    should_download: bool = True
    planned_zoom: int | None = None
    canvas_size: tuple[int, int] | None = None
    tile_grid: tuple[int, int] | None = None
    raw_image: Image.Image | None = None
    normalized_image: Image.Image | None = None
    final_image: Image.Image | None = None
    downloaded_tiles: int = 0
    metadata_record: dict[str, object] | None = None
    status: DownloadStatus | None = None


@dataclass
class SequenceContext:
    config: Mapping[str, Any]
    repository: MetadataRepository
    client: OfficialStreetViewClient
    session: requests.Session
    search_point: tuple[float, float] | None = None
    location_factory: Any | None = None
    coverage_cell: Any | None = None
    anchor_id: str | None = None
    metadata: dict[str, StreetViewMetadata] = field(default_factory=dict)
    candidate_edges: list[tuple[str, str, float, float]] = field(default_factory=list)
    validated_edges: list[VerifiedEdge] = field(default_factory=list)
    graph: dict[str, set[str]] = field(default_factory=dict)
    edge_by_nodes: dict[frozenset[str], VerifiedEdge] = field(default_factory=dict)
    ordered_components: list[list[str]] = field(default_factory=list)
    sequences: list[VerifiedSequence] = field(default_factory=list)
    download_results: dict[str, list[Any]] = field(default_factory=dict)
    complete_sequence_ids: set[str] = field(default_factory=set)
    recovered_sequences: list[tuple[str, VerifiedSequence]] = field(default_factory=list)
    collection_truncated: bool = False
    added_count: int = 0
