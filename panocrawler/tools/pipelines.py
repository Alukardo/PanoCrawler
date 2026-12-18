"""Numbered pipelines for training, audit, revalidation, and quality tools."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from panocrawler.pipeline.base import FunctionStage, Pipeline, PipelineReport, StageDefinition


@dataclass
class ToolContext:
    arguments: Any
    config: Mapping[str, Any]
    values: dict[str, Any] = field(default_factory=dict)


def run_training_pipeline(arguments: Any, config: Mapping[str, Any] | None = None) -> PipelineReport:
    from panocrawler.tools import training_pairs
    from panocrawler.application import resolve_dataset_path, resolve_project_config_path

    context = ToolContext(arguments, dict(config or {}))
    settings = training_pairs.load_training_pairs_config(project_cfg=dict(context.config))
    output_dir = resolve_project_config_path(settings.get("temp_dir", "temp"))
    output_dirs = [output_dir / "train_A", output_dir / "train_B", output_dir / "train_cond"]
    complete_metadata = resolve_dataset_path(
        context.config, context.config.get("metadata_path", "info.csv")
    )
    metadata_path = Path(arguments.input) if arguments.input else complete_metadata
    source_dir = resolve_dataset_path(context.config, context.config.get("images_dir", "pano"))
    manifest_path = resolve_dataset_path(
        context.config, context.config.get("sequence_manifest_path", "sequence_manifest.csv")
    )

    def prepare(_context: ToolContext) -> None:
        _context.values["records"] = training_pairs.screen_training_records(
            metadata_path, source_dir, manifest_path, require_ready=True, complete_metadata=complete_metadata,
        )
        training_pairs.clean_output_dirs(output_dirs)

    def generate(_context: ToolContext) -> None:
        _context.values["samples"] = training_pairs._write_training_pairs(
            _context.values.pop("records"), settings, source_dir, output_dir,
        )

    def report(_context: ToolContext) -> None:
        _context.values["output"] = str(output_dir)

    return Pipeline(
        "TrainingPairPipeline",
        "training/v1",
        [
            FunctionStage(StageDefinition("TP-01", "prepare_output", "Screen complete sequences before preparing output"), prepare),
            FunctionStage(StageDefinition("TP-02", "generate_pairs", "Select and write bidirectional training pairs"), generate),
            FunctionStage(StageDefinition("TP-03", "report_result", "Report generated sample counts and paths"), report),
        ],
    ).run(context)


def run_audit_pipeline(arguments: Any, config: Mapping[str, Any] | None = None) -> PipelineReport:
    from panocrawler.tools import sequence_audit

    context = ToolContext(arguments, dict(config or {}))

    def load(_context: ToolContext) -> None:
        _context.values["sequences"] = sequence_audit.load_sequences(Path(arguments.input))

    def analyze(_context: ToolContext) -> None:
        _context.values["report"] = sequence_audit.build_report(
            _context.values["sequences"], arguments.gap_threshold_meters
        )

    def emit(_context: ToolContext) -> None:
        report = _context.values["report"]
        if arguments.json:
            import json

            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(sequence_audit.format_text_report(report))

    return Pipeline(
        "SequenceAuditPipeline",
        "audit/v1",
        [
            FunctionStage(StageDefinition("AU-01", "load_metadata", "Load sequence metadata without mutation"), load),
            FunctionStage(StageDefinition("AU-02", "analyze_sequences", "Calculate continuity and gap statistics"), analyze),
            FunctionStage(StageDefinition("AU-03", "emit_report", "Render the audit report"), emit),
        ],
    ).run(context)


def run_revalidation_pipeline(arguments: Any, config: Mapping[str, Any] | None = None) -> PipelineReport:
    from panocrawler.tools import revalidation
    from panocrawler.application import create_official_client

    context = ToolContext(arguments, dict(config or {}))

    def load(_context: ToolContext) -> None:
        rows = revalidation.load_rows(Path(arguments.input))
        if arguments.limit is not None:
            rows = rows[: arguments.limit]
        _context.values["rows"] = rows

    def revalidate(_context: ToolContext) -> None:
        rows = _context.values["rows"]
        pano_ids = list(dict.fromkeys(row["pano_id"] for row in rows if row.get("pano_id")))
        output_dir = Path(arguments.output_dir)
        cache, fetch_stats = revalidation.fetch_metadata(
            pano_ids,
            output_dir / "official_metadata.jsonl",
            max_live_requests=arguments.max_live_requests,
            client=None if arguments.max_live_requests == 0 else create_official_client(_context.config),
        )
        graph, evidence, graph_stats = revalidation.build_verified_graph(
            rows,
            cache,
            arguments.max_distance_meters,
            arguments.conditional_max_distance_meters,
            arguments.link_heading_tolerance,
            sequence_config=dict(_context.config),
        )
        _context.values.update(
            cache=cache,
            fetch_stats=fetch_stats,
            graph=graph,
            evidence=evidence,
            graph_stats=graph_stats,
        )

    def write(_context: ToolContext) -> None:
        values = _context.values
        values["summary"] = revalidation.write_outputs(
            Path(arguments.output_dir),
            values["rows"],
            values["cache"],
            values["graph"],
            values["evidence"],
            values["fetch_stats"],
            values["graph_stats"],
            Path(arguments.input),
        )

    return Pipeline(
        "RevalidationPipeline",
        "revalidation/v1",
        [
            FunctionStage(StageDefinition("RV-01", "load_source", "Load the source CSV without modifying it"), load),
            FunctionStage(StageDefinition("RV-02", "revalidate_graph", "Fetch evidence and rebuild verified links"), revalidate),
            FunctionStage(StageDefinition("RV-03", "write_outputs", "Write corrected data and reports separately"), write),
        ],
    ).run(context)


def run_quality_pipeline(arguments: Any, config: Mapping[str, Any] | None = None) -> PipelineReport:
    from panocrawler.tools import quality_dataset
    from panocrawler.application import create_official_client

    context = ToolContext(arguments, dict(config or {}))
    client = create_official_client(context.config)

    def collect(_context: ToolContext) -> None:
        _context.values["candidates"] = quality_dataset.collect_candidates(
            arguments,
            client=client,
            search_radius=int(_context.config.get("streetview_search_radius", 50)),
        )

    def build(_context: ToolContext) -> None:
        candidates = _context.values["candidates"]
        if not candidates:
            raise RuntimeError("no panorama quality candidates found")
        _context.values["rows"] = quality_dataset.write_dataset(
            arguments, candidates, config=dict(_context.config), client=client
        )

    def evaluate(_context: ToolContext) -> None:
        rows = _context.values["rows"]
        _context.values["failed"] = sum(row["status"] != "ok" for row in rows)
        _context.values["quality_failed"] = sum(
            row["status"] == "ok" and not row["quality_pass"] for row in rows
        )
        if arguments.fail_on_quality and _context.values["quality_failed"]:
            raise RuntimeError(f"{_context.values['quality_failed']} samples failed quality thresholds")

    return Pipeline(
        "QualityDatasetPipeline",
        "quality/v1",
        [
            FunctionStage(StageDefinition("QD-01", "collect_candidates", "Select diverse official panoramas"), collect),
            FunctionStage(StageDefinition("QD-02", "build_dataset", "Download raw, base, and final samples"), build),
            FunctionStage(StageDefinition("QD-03", "evaluate_quality", "Evaluate configured quality thresholds"), evaluate),
        ],
    ).run(context)
