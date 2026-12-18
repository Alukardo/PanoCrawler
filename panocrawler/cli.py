"""Unified command-line interface for downloads, sequences, and offline tools."""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import yaml

from panocrawler.application import (
    PanoCrawlerApplication,
    create_application,
    load_config,
    resolve_dataset_path,
)
from panocrawler.core.coverage import CoverageCell, CoverageRegion, CoverageTracker
from panocrawler.core.models import DownloadStatus
from panocrawler.pipeline.contexts import SequenceContext
from panocrawler.pipeline.sequence import SequenceCrawlRunner
from panorama.config import PROJECT_ROOT, resolve_project_path
from panorama.quota import GoogleAPIQuotaExceededError

log = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m panocrawler", description="Google Street View panorama crawler")
    parser.add_argument("--config", type=Path, help="Core YAML configuration (default: config/core.yaml)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    catalog = subparsers.add_parser("scenes", help="Build, query or read the offline scene catalog")
    actions = catalog.add_subparsers(dest="action", required=True)
    build = actions.add_parser("build")
    build.add_argument("inventory", type=Path)
    search = actions.add_parser("query")
    search.add_argument("--status", default="eligible", choices=[
        "eligible", "review_required", "legacy_review_required", "protected_history", "excluded_blur", "all"
    ])
    search.add_argument("--stratum", choices=["standard", "difficult"])
    search.add_argument("--min-points", type=int, default=0)
    search.add_argument("--max-spacing", type=float)
    view = actions.add_parser("read", help="Stream one verified PNG to standard output")
    view.add_argument("scene_id")
    view.add_argument("pano_id")
    view.add_argument("--segment", type=int, required=True)
    for action in (search, view):
        action.add_argument("--purpose", choices=["route", "triplet"], required=action is view)
    for action in (build, search, view):
        action.add_argument("--index", type=Path, required=True)

    download = subparsers.add_parser("download", help="Download ordinary panoramas")
    source = download.add_mutually_exclusive_group()
    source.add_argument("--random", action="store_true", help="Download from configured random regions")
    source.add_argument("--location", nargs=2, type=float, metavar=("LAT", "LON"))
    source.add_argument("--pano-id")
    download.add_argument("--target", type=int, help="Number of new random panoramas")
    download.add_argument("--max-searches", type=int, help="Maximum random searches")
    download.add_argument("--zoom", type=int)

    sequence = subparsers.add_parser("sequence", help="Discover and download verified sequences")
    sequence.add_argument(
        "--sequence-config",
        type=Path,
        default=PROJECT_ROOT / "config" / "sequence.yaml",
        help="Sequence-specific YAML configuration",
    )
    sequence.add_argument("--location", nargs=2, type=float, metavar=("LAT", "LON"))
    sequence.add_argument("--target", type=int)
    sequence.add_argument("--max-searches", type=int)

    training = subparsers.add_parser("train-pairs", help="Build bidirectional training pairs")
    training.add_argument("--input", type=Path)

    audit = subparsers.add_parser("audit", help="Audit sequence continuity")
    audit.add_argument("--input", type=Path)
    audit.add_argument("--gap-threshold-meters", type=float, default=30.0)
    audit.add_argument("--json", action="store_true")

    revalidate = subparsers.add_parser("revalidate", help="Revalidate existing sequences")
    revalidate.add_argument("--input", type=Path)
    revalidate.add_argument("--output-dir", type=Path, default=resolve_project_path("artifacts/sequence_revalidation"))
    revalidate.add_argument("--max-distance-meters", type=float, default=12.0)
    revalidate.add_argument("--conditional-max-distance-meters", type=float, default=15.0)
    revalidate.add_argument("--link-heading-tolerance", type=float, default=10.0)
    revalidate.add_argument("--max-live-requests", type=int)
    revalidate.add_argument("--limit", type=int)

    quality = subparsers.add_parser("quality", help="Build a panorama quality dataset")
    quality.add_argument("--samples", type=int, default=12)
    quality.add_argument("--min-years", type=int, default=4)
    quality.add_argument("--max-search-attempts", type=int, default=80)
    quality.add_argument("--seed", type=int, default=42)
    quality.add_argument("--zoom", type=int)
    quality.add_argument("--delay", type=float, default=1.0)
    quality.add_argument("--output-dir", default="quality_dataset")
    quality.add_argument("--include-current", action="store_true")
    quality.add_argument("--max-bottom-black-ratio", type=float, default=0.01)
    quality.add_argument("--min-sharpness-ratio", type=float, default=0.95)
    quality.add_argument("--max-heading-diff", type=float, default=0.0)
    quality.add_argument("--fail-on-quality", action="store_true")

    visualize = subparsers.add_parser("visualize", help="Serve the local 3D visualization")
    visualize.add_argument("--port", type=int, default=8765)
    return parser


def _coverage_regions(config: dict[str, Any]) -> list[CoverageRegion]:
    path_value = config.get("random_search_regions_file")
    if not path_value:
        raise ValueError("random_search_regions_file is not configured")
    path = resolve_project_path(path_value)
    with path.open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    items = loaded.get("random_search_regions", []) if isinstance(loaded, dict) else loaded
    regions: list[CoverageRegion] = []
    for index, item in enumerate(items):
        bounds = item.get("bounds") if isinstance(item, dict) else item
        lat_min, lat_max, lon_min, lon_max = map(float, bounds)
        if lat_min < lat_max and lon_min < lon_max:
            region_id = str(item.get("name") or f"region-{index + 1:02d}") if isinstance(item, dict) else f"region-{index + 1:02d}"
            regions.append(CoverageRegion(region_id, (lat_min, lat_max, lon_min, lon_max)))
    if not regions:
        raise ValueError(f"no valid random regions in {path}")
    return regions


def _coverage_tracker(
    config: dict[str, Any],
    *,
    state_path_key: str = "crawl_coverage_state_path",
    default_state_path: str = "runtime/search_coverage.json",
) -> CoverageTracker:
    return CoverageTracker(
        resolve_project_path(config.get(state_path_key, default_state_path)),
        _coverage_regions(config),
        float(config.get("crawl_grid_spacing_meters", 25.0)),
    )


def _download_command(app: PanoCrawlerApplication, arguments: argparse.Namespace) -> int:
    if arguments.location:
        location = tuple(arguments.location)
        result = app.download(
            location=location,
            zoom=arguments.zoom,
            attributes={"search_point": f"[{location[0]:.6f}, {location[1]:.6f}]"},
        )
        _print_download_result(result)
        return 0 if result.status not in {DownloadStatus.FAILED, DownloadStatus.QUOTA_EXCEEDED} else 2
    if arguments.pano_id:
        result = app.download(pano_id=arguments.pano_id, zoom=arguments.zoom)
        _print_download_result(result)
        return 0 if result.status not in {DownloadStatus.FAILED, DownloadStatus.QUOTA_EXCEEDED} else 2

    coverage = _coverage_tracker(app.config)
    target = int(arguments.target or app.config.get("crawl_target_new", 1000))
    max_searches = int(arguments.max_searches or app.config.get("crawl_max_searches", 2000))
    batch_size = min(100, max(1, int(app.config.get("crawl_search_batch_size", 100))))
    radius = int(app.config.get("streetview_search_radius", 50))
    added = searches = 0
    quota_exceeded = False
    while added < target and searches < max_searches:
        request_count = min(batch_size, max_searches - searches, target - added)
        cells = coverage.next_cells(request_count)
        if not cells:
            break
        try:
            pano_ids = app.client.find_pano_ids([cell.location for cell in cells], radius=radius)
        except GoogleAPIQuotaExceededError:
            quota_exceeded = True
            break
        except Exception as exc:
            log.error("Coverage search batch failed; pending cells retained: %s", exc)
            break
        resolved_in_batch: set[str] = set()
        for cell, pano_id in zip(cells, pano_ids):
            searches += 1
            if not pano_id:
                coverage.record(cell, "no_panorama")
                continue
            if pano_id in resolved_in_batch:
                coverage.record(cell, "duplicate_pano", pano_id)
                continue
            resolved_in_batch.add(pano_id)
            result = app.download(
                pano_id=pano_id,
                zoom=arguments.zoom,
                attributes={"search_point": _format_location(cell.location)},
            )
            _print_download_result(result)
            if result.status == DownloadStatus.QUOTA_EXCEEDED:
                quota_exceeded = True
                break
            coverage.record(cell, str(result.status), pano_id)
            if result.status == DownloadStatus.CREATED:
                added += 1
            if searches < max_searches and added < target:
                time.sleep(random.uniform(float(app.config.get("min_delay", 3)), float(app.config.get("max_delay", 8))))
        if quota_exceeded:
            break
    print(json.dumps({"created": added, "target": target, "searches": searches, "coverage": coverage.snapshot()}))
    return 0 if added >= target else 2


def _sequence_command(app: PanoCrawlerApplication, arguments: argparse.Namespace) -> int:
    with arguments.sequence_config.open(encoding="utf-8") as handle:
        sequence_values = yaml.safe_load(handle) or {}
    if not isinstance(sequence_values, dict):
        raise ValueError(f"sequence configuration must be a mapping: {arguments.sequence_config}")
    sequence_config = {**app.config, **sequence_values}
    explicit = tuple(arguments.location) if arguments.location else None
    coverage = None if explicit else _coverage_tracker(
        sequence_config,
        state_path_key="sequence_coverage_state_path",
        default_state_path="runtime/sequence_search_coverage.json",
    )
    truncated_searches = 0

    def context_factory() -> SequenceContext:
        cell: CoverageCell | None = None
        if coverage is not None:
            cells = coverage.next_cells(1)
            if not cells:
                raise StopIteration
            cell = cells[0]
        return SequenceContext(
            config=sequence_config,
            repository=app.repository,
            client=app.client,
            session=app.session,
            search_point=explicit if cell is None else cell.location,
            coverage_cell=cell,
        )

    def on_result(context: SequenceContext, report) -> None:
        nonlocal truncated_searches
        truncated_searches += int(context.collection_truncated)
        if coverage is None or context.coverage_cell is None:
            return
        if not report.success and "quota" in (report.error or "").lower():
            return
        outcome = "created" if context.added_count else ("no_new" if report.success else "failed")
        coverage.record(context.coverage_cell, outcome, context.anchor_id)

    target = int(arguments.target or app.config.get("crawl_target_new", 1000))
    max_searches = 1 if explicit else int(arguments.max_searches or app.config.get("crawl_max_searches", 2000))
    added, reports = SequenceCrawlRunner().run(
        context_factory,
        target_new=target,
        max_searches=max_searches,
        on_result=on_result,
    )
    summary = {
        "created": added,
        "searches": len(reports),
        "successful_searches": sum(r.success for r in reports),
        "candidate_truncations": truncated_searches,
    }
    if coverage is not None:
        summary["coverage"] = coverage.snapshot()
    print(json.dumps(summary))
    return 0 if all(report.success for report in reports) else 2


def _print_download_result(result) -> None:
    print(
        json.dumps(
            {
                "status": result.status,
                "pano_id": result.panorama.pano_id if result.panorama else None,
                "image_path": str(result.image_path) if result.image_path else None,
                "downloaded_tiles": result.downloaded_tiles,
                "failed_stage": result.failed_stage_id,
                "error": result.error,
            },
            ensure_ascii=False,
        )
    )


def _format_location(location: tuple[float, float]) -> str:
    return f"[{location[0]:.6f}, {location[1]:.6f}]"


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    arguments = _parser().parse_args(argv)
    if arguments.command == "scenes":
        from panocrawler.tools import scene_index

        try:
            if arguments.action == "build":
                result = scene_index.rebuild(arguments.inventory, arguments.index)
            elif arguments.action == "query":
                result = scene_index.query(
                    arguments.index, status=arguments.status, purpose=arguments.purpose,
                    stratum=arguments.stratum, min_points=arguments.min_points,
                    max_spacing=arguments.max_spacing,
                )
            else:
                views = scene_index.read_views(
                    arguments.index, arguments.scene_id, arguments.purpose, arguments.segment,
                    [arguments.pano_id],
                )
                sys.stdout.buffer.write(views[0][1])
                return 0
            print(json.dumps(result))
            return 0
        except (OSError, ValueError, KeyError, TypeError) as error:
            log.error("Scene catalog: %s", error)
            return 2
    if arguments.command in {"download", "sequence"}:
        app = create_application(arguments.config)
        return _download_command(app, arguments) if arguments.command == "download" else _sequence_command(app, arguments)
    if arguments.command == "train-pairs":
        from panocrawler.tools.pipelines import run_training_pipeline

        return 0 if run_training_pipeline(arguments, load_config(arguments.config)).success else 2
    if arguments.command == "audit":
        from panocrawler.tools.pipelines import run_audit_pipeline

        config = load_config(arguments.config)
        if arguments.input is None:
            arguments.input = resolve_dataset_path(config, config.get("metadata_path", "info.csv"))
        return 0 if run_audit_pipeline(arguments, config).success else 2
    if arguments.command == "revalidate":
        from panocrawler.tools.pipelines import run_revalidation_pipeline

        config = load_config(arguments.config)
        if arguments.input is None:
            arguments.input = resolve_dataset_path(config, config.get("metadata_path", "info.csv"))
        return 0 if run_revalidation_pipeline(arguments, config).success else 2
    if arguments.command == "quality":
        from panocrawler.tools.pipelines import run_quality_pipeline

        return 0 if run_quality_pipeline(arguments, load_config(arguments.config)).success else 2
    if arguments.command == "visualize":
        from panocrawler.tools.visualization import serve

        config = load_config(arguments.config)
        metadata_path = resolve_dataset_path(config, config.get("metadata_path", "info.csv"))
        serve(PROJECT_ROOT, metadata_path, port=arguments.port)
        return 0
    raise AssertionError(f"unhandled command: {arguments.command}")
