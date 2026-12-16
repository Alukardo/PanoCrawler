"""sequence/v1: the readable SQ-01 through SQ-14 sequence pipeline."""

from __future__ import annotations

import logging
import random
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

from panorama.search import Panorama
from panorama.sequence_graph import (
    VerifiedEdge,
    VerifiedSequence,
    balanced_chunks,
    build_verified_sequences,
    distance_gate_accepts,
    haversine_meters,
    stable_sequence_id,
    turn_angle_degrees,
)
from panorama.sequence_store import upsert_manifest, upsert_sequence_edges

from panocrawler.core.models import DownloadStatus
from panocrawler.core.storage import MetadataRepository
from panocrawler.pipeline.base import FunctionStage, Pipeline, PipelineReport, StageDefinition
from panocrawler.pipeline.contexts import SequenceContext
from panocrawler.pipeline.download import DownloadPipeline, create_download_context

log = logging.getLogger(__name__)

SEQUENCE_STAGE_DEFINITIONS = (
    StageDefinition("SQ-01", "validate_sequence_request", "Validate sequence length, distance, date, and heading settings"),
    StageDefinition("SQ-02", "select_search_point", "Select or accept the search coordinate"),
    StageDefinition("SQ-03", "resolve_anchor", "Resolve the official anchor panorama"),
    StageDefinition("SQ-04", "collect_linked_metadata", "Expand candidate metadata through official links"),
    StageDefinition("SQ-05", "build_candidate_edges", "Build mutual official-link edge candidates"),
    StageDefinition("SQ-06", "validate_edges", "Validate dates, distances, and reciprocal headings"),
    StageDefinition("SQ-07", "prune_graph", "Apply degree and sharp-turn constraints"),
    StageDefinition("SQ-08", "order_components", "Order connected components into linear chains"),
    StageDefinition("SQ-09", "split_and_classify_sequences", "Split chains and classify download eligibility"),
    StageDefinition("SQ-10", "persist_sequence_plan", "Persist verified edges and initial lifecycle state"),
    StageDefinition("SQ-11", "download_members", "Download every eligible member through DownloadPipeline"),
    StageDefinition("SQ-12", "audit_download_results", "Audit image and metadata completeness"),
    StageDefinition("SQ-13", "recover_subsequences", "Recover eligible subsequences after member failures"),
    StageDefinition("SQ-14", "finalize_sequence", "Persist final membership and lifecycle state"),
)


def _value(context: SequenceContext, key: str, default: Any) -> Any:
    return context.config.get(key, default)


def _dataset_artifact_path(context: SequenceContext, key: str, default: str) -> Path:
    value = Path(str(_value(context, key, default))).expanduser()
    return value if value.is_absolute() else context.repository.metadata_path.parent / value


def _validate_sequence_request(context: SequenceContext) -> None:
    minimum = int(_value(context, "sequence_min_length", 3))
    maximum = int(_value(context, "sequence_max_length", 20))
    review = int(_value(context, "sequence_review_min_length", 2))
    normal_distance = float(_value(context, "sequence_max_step_distance", 12.0))
    conditional_distance = float(_value(context, "sequence_conditional_max_step_distance", 15.0))
    tolerance = float(_value(context, "sequence_link_heading_tolerance", 10.0))
    candidate_limit = int(_value(context, "sequence_candidate_limit", 60))
    if not 1 <= review <= minimum <= maximum:
        raise ValueError("sequence lengths must satisfy 1 <= review <= minimum <= maximum")
    if not 0 < normal_distance <= conditional_distance:
        raise ValueError("sequence distance thresholds are invalid")
    if not 0 <= tolerance <= 180:
        raise ValueError("sequence heading tolerance must be between 0 and 180 degrees")
    if candidate_limit < 1:
        raise ValueError("sequence candidate limit must be positive")


def _select_search_point(context: SequenceContext) -> None:
    if context.search_point is None:
        if context.location_factory is None:
            raise ValueError("sequence pipeline requires a search point or location factory")
        context.search_point = context.location_factory()
    lat, lon = context.search_point
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("search point is outside valid latitude/longitude bounds")


def _resolve_anchor(context: SequenceContext) -> None:
    assert context.search_point is not None
    radius = int(_value(context, "streetview_search_radius", 50))
    context.anchor_id = context.client.find_pano_ids([context.search_point], radius=radius)[0]
    if not context.anchor_id:
        raise LookupError(f"no sequence anchor found within {radius}m")


def _collect_linked_metadata(context: SequenceContext) -> None:
    assert context.anchor_id is not None
    limit = int(_value(context, "sequence_candidate_limit", 60))
    require_date = bool(_value(context, "sequence_require_date", True))
    queue, queued = deque([context.anchor_id]), {context.anchor_id}
    while queue and len(context.metadata) < limit:
        pano_id = queue.popleft()
        item = context.client.get_metadata(pano_id)
        context.metadata[pano_id] = item
        if require_date and not item.date:
            continue
        for link in item.links:
            if link.pano_id in queued:
                continue
            if len(queued) >= limit:
                context.collection_truncated = True
                continue
            queued.add(link.pano_id)
            queue.append(link.pano_id)
    context.collection_truncated = context.collection_truncated or bool(
        queue and len(context.metadata) >= limit
    )
    if context.collection_truncated:
        log.warning(
            "Sequence candidate collection reached limit=%d anchor=%s",
            limit,
            context.anchor_id,
        )


def _build_candidate_edges(context: SequenceContext) -> None:
    links = {
        pano_id: {link.pano_id: link.heading for link in item.links}
        for pano_id, item in context.metadata.items()
    }
    for pano_a, neighbors in links.items():
        for pano_b, heading_a in neighbors.items():
            if pano_b not in context.metadata or pano_a >= pano_b:
                continue
            if pano_a not in links.get(pano_b, {}):
                continue
            context.candidate_edges.append((pano_a, pano_b, heading_a, links[pano_b][pano_a]))


def _validate_edges(context: SequenceContext) -> None:
    require_date = bool(_value(context, "sequence_require_date", True))
    maximum = float(_value(context, "sequence_max_step_distance", 12.0))
    conditional = float(_value(context, "sequence_conditional_max_step_distance", 15.0))
    tolerance = float(_value(context, "sequence_link_heading_tolerance", 10.0))
    for pano_a, pano_b, heading_a, heading_b in context.candidate_edges:
        metadata_a, metadata_b = context.metadata[pano_a], context.metadata[pano_b]
        if require_date and (not metadata_a.date or not metadata_b.date):
            continue
        if metadata_a.date != metadata_b.date:
            continue
        distance = haversine_meters(metadata_a, metadata_b)
        if not distance_gate_accepts(
            distance,
            heading_a,
            heading_b,
            max_distance_m=maximum,
            conditional_max_distance_m=conditional,
            heading_tolerance=tolerance,
        ):
            continue
        context.validated_edges.append(
            VerifiedEdge(pano_a, pano_b, distance, heading_a, heading_b, metadata_a.date or "")
        )


def _prune_graph(context: SequenceContext) -> None:
    context.graph = {pano_id: set() for pano_id in context.metadata}
    for edge in sorted(context.validated_edges, key=lambda value: value.distance_m):
        if len(context.graph[edge.pano_a]) >= 2 or len(context.graph[edge.pano_b]) >= 2:
            continue
        context.graph[edge.pano_a].add(edge.pano_b)
        context.graph[edge.pano_b].add(edge.pano_a)
        context.edge_by_nodes[frozenset((edge.pano_a, edge.pano_b))] = edge
    minimum_turn = float(_value(context, "sequence_min_turn_angle", 120.0))
    changed = True
    while changed:
        changed = False
        for node, neighbors in list(context.graph.items()):
            if len(neighbors) != 2:
                continue
            left, right = sorted(neighbors)
            if turn_angle_degrees(context.metadata[left], context.metadata[node], context.metadata[right]) >= minimum_turn:
                continue
            drop = max(
                (left, right),
                key=lambda value: context.edge_by_nodes[frozenset((node, value))].distance_m,
            )
            context.graph[node].remove(drop)
            context.graph[drop].remove(node)
            context.edge_by_nodes.pop(frozenset((node, drop)), None)
            changed = True


def _order_components(context: SequenceContext) -> None:
    minimum = int(_value(context, "sequence_review_min_length", 2))
    remaining = set(context.graph)
    while remaining:
        start = min(remaining)
        queue, component = deque([start]), []
        remaining.remove(start)
        while queue:
            node = queue.popleft()
            component.append(node)
            for neighbor in sorted(context.graph[node]):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    queue.append(neighbor)
        if len(component) < minimum:
            continue
        endpoints = sorted(node for node in component if len(context.graph[node]) == 1)
        current = endpoints[0] if endpoints else min(component)
        ordered: list[str] = []
        previous: str | None = None
        while current not in ordered:
            ordered.append(current)
            choices = sorted(context.graph[current] - ({previous} if previous else set()))
            if not choices:
                break
            previous, current = current, choices[0]
        context.ordered_components.append(ordered)


def _split_and_classify_sequences(context: SequenceContext) -> None:
    minimum = int(_value(context, "sequence_min_length", 3))
    maximum = int(_value(context, "sequence_max_length", 20))
    for ordered in context.ordered_components:
        chunks = [ordered] if len(ordered) < minimum else balanced_chunks(ordered, minimum, maximum)
        for chunk in chunks:
            edges: list[VerifiedEdge] = []
            for index, (pano_a, pano_b) in enumerate(zip(chunk, chunk[1:])):
                source = context.edge_by_nodes[frozenset((pano_a, pano_b))]
                turn = None
                if index + 2 < len(chunk):
                    turn = turn_angle_degrees(
                        context.metadata[pano_a],
                        context.metadata[pano_b],
                        context.metadata[chunk[index + 2]],
                    )
                edges.append(VerifiedEdge(**{**source.__dict__, "turn_angle": turn}))
            context.sequences.append(
                VerifiedSequence(stable_sequence_id(chunk), tuple(chunk), tuple(edges), len(chunk) >= minimum)
            )
    context.sequences.sort(key=lambda value: value.sequence_id)


def _persist_sequence_plan(context: SequenceContext) -> None:
    edges_path = _dataset_artifact_path(context, "sequence_edges_path", "sequence_edges.csv")
    manifest_path = _dataset_artifact_path(context, "sequence_manifest_path", "sequence_manifest.csv")
    for sequence in context.sequences:
        upsert_sequence_edges(sequence, path=edges_path)
        status = "validated" if sequence.eligible else "review_only"
        upsert_manifest(sequence.sequence_id, len(sequence.pano_ids), 0, status, path=manifest_path)


def _download_members(context: SequenceContext) -> None:
    assert context.search_point is not None
    download_pipeline = DownloadPipeline()
    minimum_delay = float(_value(context, "min_delay", 3.0))
    maximum_delay = float(_value(context, "max_delay", 8.0))
    manifest_path = _dataset_artifact_path(context, "sequence_manifest_path", "sequence_manifest.csv")
    for sequence in context.sequences:
        if not sequence.eligible:
            continue
        upsert_manifest(sequence.sequence_id, len(sequence.pano_ids), 0, "downloading", path=manifest_path)
        results = []
        for step, pano_id in enumerate(sequence.pano_ids):
            metadata = context.metadata[pano_id]
            result = download_pipeline.run(
                create_download_context(
                    config=context.config,
                    repository=context.repository,
                    client=context.client,
                    session=context.session,
                    panorama=Panorama.from_official_metadata(metadata),
                    metadata=metadata,
                    attributes={
                        "search_point": f"[{context.search_point[0]:.6f}, {context.search_point[1]:.6f}]",
                        "search_point_id": sequence.sequence_id,
                        "step_index": step,
                    },
                )
            )
            results.append(result)
            if result.status == DownloadStatus.CREATED:
                context.added_count += 1
            downloaded_count = sum(
                context.repository.image_exists(member_id)
                for member_id in sequence.pano_ids[: step + 1]
            )
            upsert_manifest(
                sequence.sequence_id,
                len(sequence.pano_ids),
                downloaded_count,
                "downloading",
                path=manifest_path,
            )
            if step + 1 < len(sequence.pano_ids):
                time.sleep(random.uniform(minimum_delay, maximum_delay))
        context.download_results[sequence.sequence_id] = results


def _audit_download_results(context: SequenceContext) -> None:
    records = context.repository.load_records()
    for sequence in context.sequences:
        if not sequence.eligible:
            continue
        complete = all(
            context.repository.image_exists(pano_id) and pano_id in records
            for pano_id in sequence.pano_ids
        )
        if complete:
            context.complete_sequence_ids.add(sequence.sequence_id)


def _recover_subsequences(context: SequenceContext) -> None:
    minimum = int(_value(context, "sequence_min_length", 3))
    maximum = int(_value(context, "sequence_max_length", 20))
    for sequence in context.sequences:
        if not sequence.eligible or sequence.sequence_id in context.complete_sequence_ids:
            continue
        successful = {
            pano_id: context.metadata[pano_id]
            for pano_id in sequence.pano_ids
            if context.repository.image_exists(pano_id) and context.repository.has_metadata(pano_id)
        }
        recovered = build_verified_sequences(
            successful,
            min_length=minimum,
            max_length=maximum,
            max_distance_m=float(_value(context, "sequence_max_step_distance", 12.0)),
            conditional_max_distance_m=float(_value(context, "sequence_conditional_max_step_distance", 15.0)),
            link_heading_tolerance=float(_value(context, "sequence_link_heading_tolerance", 10.0)),
            min_turn_angle=float(_value(context, "sequence_min_turn_angle", 120.0)),
            require_date=bool(_value(context, "sequence_require_date", True)),
        )
        context.recovered_sequences.extend((sequence.sequence_id, item) for item in recovered if item.eligible)


def _finalize_sequence(context: SequenceContext) -> None:
    assert context.search_point is not None
    edges_path = _dataset_artifact_path(context, "sequence_edges_path", "sequence_edges.csv")
    manifest_path = _dataset_artifact_path(context, "sequence_manifest_path", "sequence_manifest.csv")
    for sequence in context.sequences:
        if not sequence.eligible:
            continue
        ready = sequence.sequence_id in context.complete_sequence_ids
        count = len(sequence.pano_ids) if ready else sum(
            context.repository.image_exists(pano_id) for pano_id in sequence.pano_ids
        )
        upsert_manifest(
            sequence.sequence_id,
            len(sequence.pano_ids),
            count,
            "ready" if ready else "failed",
            path=manifest_path,
        )
    for parent_id, recovered in context.recovered_sequences:
        for step, pano_id in enumerate(recovered.pano_ids):
            panorama = Panorama.from_official_metadata(context.metadata[pano_id])
            context.repository.upsert_metadata(
                context.repository.build_record(
                    panorama,
                    {
                        "search_point": f"[{context.search_point[0]:.6f}, {context.search_point[1]:.6f}]",
                        "search_point_id": recovered.sequence_id,
                        "step_index": step,
                    },
                )
            )
        upsert_sequence_edges(recovered, path=edges_path)
        upsert_manifest(
            recovered.sequence_id,
            len(recovered.pano_ids),
            len(recovered.pano_ids),
            "ready",
            path=manifest_path,
            parent_sequence_id=parent_id,
        )


class SequencePipeline:
    name = "SequencePipeline"
    version = "sequence/v1"

    def __init__(self):
        functions = (
            _validate_sequence_request,
            _select_search_point,
            _resolve_anchor,
            _collect_linked_metadata,
            _build_candidate_edges,
            _validate_edges,
            _prune_graph,
            _order_components,
            _split_and_classify_sequences,
            _persist_sequence_plan,
            _download_members,
            _audit_download_results,
            _recover_subsequences,
            _finalize_sequence,
        )
        self.pipeline = Pipeline(
            self.name,
            self.version,
            [FunctionStage(definition, function) for definition, function in zip(SEQUENCE_STAGE_DEFINITIONS, functions)],
        )

    @property
    def stage_ids(self) -> tuple[str, ...]:
        return self.pipeline.stage_ids

    def run(self, context: SequenceContext) -> PipelineReport:
        return self.pipeline.run(context)


class SequenceCrawlRunner:
    """Repeat SequencePipeline without owning any graph or download behavior."""

    def __init__(self, pipeline: SequencePipeline | None = None):
        self.pipeline = pipeline or SequencePipeline()

    def run(
        self,
        context_factory: Callable[[], SequenceContext],
        *,
        target_new: int,
        max_searches: int,
        on_result: Callable[[SequenceContext, PipelineReport], None] | None = None,
    ) -> tuple[int, list[PipelineReport]]:
        added = 0
        reports: list[PipelineReport] = []
        for _ in range(max_searches):
            if added >= target_new:
                break
            try:
                context = context_factory()
            except StopIteration:
                break
            report = self.pipeline.run(context)
            reports.append(report)
            added += context.added_count
            if on_result is not None:
                on_result(context, report)
            if not report.success and "quota" in (report.error or "").lower():
                break
        return added, reports
