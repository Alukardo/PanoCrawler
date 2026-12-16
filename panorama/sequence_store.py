"""Atomic persistence for verified sequence edges and lifecycle state."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Iterable

from .config import cfg, resolve_images_path
from .sequence_graph import VerifiedSequence

EDGE_FIELDS = [
    "sequence_id", "from_pano_id", "to_pano_id", "from_step", "to_step",
    "distance_m", "heading_a_to_b", "heading_b_to_a", "date", "turn_angle", "verified_at",
]
MANIFEST_FIELDS = [
    "sequence_id", "parent_sequence_id", "planned_count", "downloaded_count",
    "status", "verified_at", "updated_at",
]
MANIFEST_STATUSES = {
    "discovered", "validated", "downloading", "ready", "failed", "review_only",
    # Legacy states remain readable while existing datasets transition.
    "planned", "partial", "rejected", "insufficient_length",
}


def _default_edges_path() -> Path:
    return resolve_images_path(cfg.get("sequence_edges_path", "sequence_edges.csv"))


def _default_manifest_path() -> Path:
    return resolve_images_path(cfg.get("sequence_manifest_path", "sequence_manifest.csv"))


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _atomic_write(path: Path, fields: list[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=path.parent, prefix=path.name, suffix=".tmp", delete=False
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)
        temp_path = Path(handle.name)
    temp_path.replace(path)


def upsert_manifest(
    sequence_id: str,
    planned_count: int,
    downloaded_count: int,
    status: str,
    *,
    path: Path | None = None,
    verified_at: str | None = None,
    parent_sequence_id: str | None = None,
) -> None:
    if status not in MANIFEST_STATUSES:
        raise ValueError(f"invalid sequence status: {status}")
    path = path or _default_manifest_path()
    rows = {row["sequence_id"]: row for row in _read_rows(path) if row.get("sequence_id")}
    now = datetime.now(timezone.utc).isoformat()
    previous = rows.get(sequence_id, {})
    rows[sequence_id] = {
        "sequence_id": sequence_id,
        "parent_sequence_id": parent_sequence_id or previous.get("parent_sequence_id") or "",
        "planned_count": planned_count,
        "downloaded_count": downloaded_count,
        "status": status,
        "verified_at": verified_at or previous.get("verified_at") or now,
        "updated_at": now,
    }
    _atomic_write(path, MANIFEST_FIELDS, rows.values())


def upsert_sequence_edges(
    sequence: VerifiedSequence, *, path: Path | None = None, verified_at: str | None = None
) -> None:
    path = path or _default_edges_path()
    existing = [row for row in _read_rows(path) if row.get("sequence_id") != sequence.sequence_id]
    timestamp = verified_at or datetime.now(timezone.utc).isoformat()
    steps = {pano_id: index for index, pano_id in enumerate(sequence.pano_ids)}
    for edge in sequence.edges:
        existing.append({
            "sequence_id": sequence.sequence_id,
            "from_pano_id": edge.pano_a,
            "to_pano_id": edge.pano_b,
            "from_step": steps[edge.pano_a],
            "to_step": steps[edge.pano_b],
            "distance_m": f"{edge.distance_m:.3f}",
            "heading_a_to_b": f"{edge.heading_a_to_b:.6f}",
            "heading_b_to_a": f"{edge.heading_b_to_a:.6f}",
            "date": edge.date,
            "turn_angle": "" if edge.turn_angle is None else f"{edge.turn_angle:.3f}",
            "verified_at": timestamp,
        })
    _atomic_write(path, EDGE_FIELDS, existing)


def ready_sequence_ids(path: Path | None = None, *, minimum_count: int = 3) -> set[str]:
    path = path or _default_manifest_path()
    return {
        row["sequence_id"]
        for row in _read_rows(path)
        if row.get("status") == "ready" and int(row.get("downloaded_count") or 0) >= minimum_count
    }
