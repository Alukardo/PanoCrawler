"""download/v1: the readable DL-01 through DL-11 panorama pipeline."""

from __future__ import annotations

import os
from typing import Any, Mapping

import numpy as np
import requests
from PIL import Image

from panorama.download import (
    MapsTileAPIDownloader,
    choose_best_zoom_for_output,
    get_session,
    get_tile_grid_for_canvas,
)
from panorama.official_streetview import OfficialStreetViewClient, get_official_client
from panorama.panorama_transform import PanoramaTransformer
from panorama.process_images import crop_black_edge_from_image
from panorama.search import Panorama

from panocrawler.core.models import DownloadResult, DownloadStatus
from panocrawler.core.storage import MetadataRepository
from panocrawler.pipeline.base import FunctionStage, Pipeline, StageDefinition
from panocrawler.pipeline.contexts import DownloadContext

DOWNLOAD_STAGE_DEFINITIONS = (
    StageDefinition("DL-01", "validate_request", "Validate coordinates, pano ID, radius, and output settings"),
    StageDefinition("DL-02", "resolve_panorama", "Resolve the requested panorama ID"),
    StageDefinition("DL-03", "fetch_metadata", "Fetch official panorama metadata"),
    StageDefinition("DL-04", "check_existing_output", "Decide whether to download, skip, or repair metadata"),
    StageDefinition("DL-05", "plan_tile_grid", "Choose zoom and calculate the tile canvas"),
    StageDefinition("DL-06", "download_and_stitch_tiles", "Download and stitch tiles into one canvas"),
    StageDefinition("DL-07", "normalize_image", "Crop black edges and resize to the configured output"),
    StageDefinition("DL-08", "apply_orientation", "Apply the configured panorama orientation mode"),
    StageDefinition("DL-09", "validate_image", "Validate the completed panorama image"),
    StageDefinition("DL-10", "persist_image", "Atomically persist the panorama PNG"),
    StageDefinition("DL-11", "persist_metadata", "Upsert info.csv and finalize the result"),
)


def _validate_request(context: DownloadContext) -> None:
    supplied = sum(value is not None for value in (context.location, context.pano_id, context.panorama))
    if supplied != 1:
        raise ValueError("provide exactly one of location, pano_id, or panorama")
    if context.pano_id is not None and not context.pano_id.strip():
        raise ValueError("pano_id cannot be blank")
    if context.location is not None:
        lat, lon = context.location
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError("location is outside valid latitude/longitude bounds")
    if context.radius <= 0:
        raise ValueError("radius must be positive")
    output_size = tuple(context.config.get("output_size", (1024, 512)))
    if len(output_size) != 2 or min(map(int, output_size)) <= 0:
        raise ValueError("output_size must contain two positive integers")


def _resolve_panorama(context: DownloadContext) -> None:
    if context.panorama is not None:
        context.pano_id = context.panorama.pano_id
        return
    if context.pano_id:
        return
    assert context.location is not None
    context.pano_id = context.client.find_pano_ids([context.location], radius=context.radius)[0]
    if not context.pano_id:
        raise LookupError(f"no official panorama found within {context.radius}m")


def _fetch_metadata(context: DownloadContext) -> None:
    if context.metadata is None:
        assert context.pano_id is not None
        context.metadata = context.client.get_metadata(context.pano_id)
    if context.panorama is None:
        context.panorama = Panorama.from_official_metadata(context.metadata)
    context.metadata_record = context.repository.build_record(context.panorama, context.attributes)
    context.image_path = context.repository.image_path(context.panorama.pano_id)


def _check_existing_output(context: DownloadContext) -> None:
    assert context.panorama is not None
    context.image_existed = context.repository.image_exists(context.panorama.pano_id)
    context.metadata_existed = context.repository.has_metadata(context.panorama.pano_id)
    context.should_download = not context.image_existed
    if context.image_existed and context.metadata_existed:
        context.status = DownloadStatus.ALREADY_EXISTS
    elif context.image_existed:
        context.status = DownloadStatus.METADATA_REPAIRED


def _plan_tile_grid(context: DownloadContext) -> None:
    if not context.should_download:
        return
    assert context.panorama is not None
    output_size = tuple(map(int, context.config.get("output_size", (1024, 512))))
    context.planned_zoom = context.zoom
    if context.planned_zoom is None:
        context.planned_zoom = choose_best_zoom_for_output(context.panorama, output_size)
    context.canvas_size = context.panorama.get_canvas_size(context.planned_zoom)
    context.tile_grid = get_tile_grid_for_canvas(
        context.canvas_size,
        (context.panorama.tile_width, context.panorama.tile_height),
    )


def _download_and_stitch_tiles(context: DownloadContext) -> None:
    if not context.should_download:
        return
    assert context.panorama is not None
    assert context.planned_zoom is not None and context.canvas_size is not None and context.tile_grid is not None
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is not configured")
    downloader = MapsTileAPIDownloader(
        api_key,
        client=context.client,
        timeout=float(context.config.get("tile_timeout", 20)),
        max_retries=int(context.config.get("max_retries", 3)),
    )
    raw = Image.new("RGB", context.canvas_size)
    cols, rows = context.tile_grid
    for tile in downloader.iter_tiles(
        context.panorama.pano_id,
        context.planned_zoom,
        context.session,
        cols=cols,
        rows=rows,
    ):
        raw.paste(tile.image, (tile.x * context.panorama.tile_width, tile.y * context.panorama.tile_height))
        context.downloaded_tiles += 1
    if context.downloaded_tiles == 0:
        raise RuntimeError(f"no tiles downloaded for {context.panorama.pano_id}")
    context.raw_image = raw


def _normalize_image(context: DownloadContext) -> None:
    if not context.should_download:
        return
    assert context.raw_image is not None
    cropped = crop_black_edge_from_image(
        context.raw_image,
        threshold=int(context.config.get("black_threshold", 15)),
        bottom_black_edge_ratio=float(context.config.get("bottom_black_edge_ratio", 0.05)),
        horizontal_redundancy_mad_threshold=float(
            context.config.get("horizontal_redundancy_mad_threshold", 5.0)
        ),
    )
    output_size = tuple(map(int, context.config.get("output_size", (1024, 512))))
    context.normalized_image = cropped.resize(output_size)


def _apply_orientation(context: DownloadContext) -> None:
    if not context.should_download:
        return
    assert context.normalized_image is not None and context.panorama is not None
    transformer = PanoramaTransformer.from_config(context.config)
    context.final_image = transformer.transform(
        context.normalized_image,
        heading=context.panorama.heading,
        pitch=context.panorama.pitch,
        roll=context.panorama.roll,
    )


def _validate_image(context: DownloadContext) -> None:
    if not context.should_download:
        return
    if context.final_image is None or context.downloaded_tiles <= 0:
        raise ValueError("download pipeline did not produce an image")
    expected = tuple(map(int, context.config.get("output_size", (1024, 512))))
    if context.final_image.size != expected:
        raise ValueError(f"unexpected output size: {context.final_image.size}, expected {expected}")
    if context.final_image.mode not in {"RGB", "RGBA"}:
        raise ValueError(f"unexpected output mode: {context.final_image.mode}")
    if np.asarray(context.final_image).size == 0:
        raise ValueError("output image is empty")


def _persist_image(context: DownloadContext) -> None:
    if not context.should_download:
        return
    assert context.panorama is not None and context.final_image is not None
    context.image_path = context.repository.persist_image(context.panorama.pano_id, context.final_image)
    context.status = DownloadStatus.CREATED


def _persist_metadata(context: DownloadContext) -> None:
    assert context.metadata_record is not None
    context.repository.upsert_metadata(context.metadata_record)
    if context.status is None:
        context.status = DownloadStatus.CREATED


class DownloadPipeline:
    name = "DownloadPipeline"
    version = "download/v1"

    def __init__(self):
        functions = (
            _validate_request,
            _resolve_panorama,
            _fetch_metadata,
            _check_existing_output,
            _plan_tile_grid,
            _download_and_stitch_tiles,
            _normalize_image,
            _apply_orientation,
            _validate_image,
            _persist_image,
            _persist_metadata,
        )
        self.pipeline = Pipeline(
            self.name,
            self.version,
            [FunctionStage(definition, function) for definition, function in zip(DOWNLOAD_STAGE_DEFINITIONS, functions)],
        )

    @property
    def stage_ids(self) -> tuple[str, ...]:
        return self.pipeline.stage_ids

    def run(self, context: DownloadContext) -> DownloadResult:
        report = self.pipeline.run(context)
        if report.success:
            return DownloadResult(
                status=context.status or DownloadStatus.CREATED,
                panorama=context.panorama,
                image_path=context.image_path,
                metadata_persisted=True,
                downloaded_tiles=context.downloaded_tiles,
            )
        status = DownloadStatus.FAILED
        if report.failed_stage_id == "DL-11" and context.image_path and context.image_path.exists():
            status = DownloadStatus.IMAGE_SAVED_METADATA_FAILED
        if "quota" in (report.error or "").lower() or "soft limit" in (report.error or "").lower():
            status = DownloadStatus.QUOTA_EXCEEDED
        return DownloadResult(
            status=status,
            panorama=context.panorama,
            image_path=context.image_path,
            metadata_persisted=False,
            downloaded_tiles=context.downloaded_tiles,
            failed_stage_id=report.failed_stage_id,
            error=report.error,
        )


def create_download_pipeline() -> DownloadPipeline:
    return DownloadPipeline()


def create_download_context(
    *,
    config: Mapping[str, Any] | None = None,
    repository: MetadataRepository | None = None,
    client: OfficialStreetViewClient | None = None,
    session: requests.Session | None = None,
    location: tuple[float, float] | None = None,
    pano_id: str | None = None,
    panorama: Panorama | None = None,
    metadata=None,
    radius: int | None = None,
    zoom: int | None = None,
    attributes: Mapping[str, object] | None = None,
) -> DownloadContext:
    if config is None:
        raise ValueError("create_download_context requires explicit config")
    config = dict(config)
    from panocrawler.application import resolve_dataset_path

    repository = repository or MetadataRepository(
        resolve_dataset_path(config, config.get("images_dir", "pano")),
        resolve_dataset_path(config, config.get("metadata_path", "info.csv")),
    )
    repository.initialize()
    return DownloadContext(
        config=config,
        repository=repository,
        client=client or get_official_client(),
        session=session or get_session(),
        location=location,
        pano_id=pano_id,
        panorama=panorama,
        metadata=metadata,
        radius=int(radius or config.get("streetview_search_radius", 50)),
        zoom=zoom,
        attributes=dict(attributes or {}),
    )
