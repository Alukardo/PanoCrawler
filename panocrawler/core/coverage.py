"""Persistent, deterministic spatial coverage sampling for crawl runners."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterable, Mapping

METERS_PER_LATITUDE_DEGREE = 111_320.0


@dataclass(frozen=True)
class CoverageRegion:
    region_id: str
    bounds: tuple[float, float, float, float]


@dataclass(frozen=True)
class CoverageCell:
    region_id: str
    index: int
    location: tuple[float, float]


class CoverageTracker:
    """Generate unrepeated grid cells and atomically persist crawl progress."""

    def __init__(self, path: Path, regions: Iterable[CoverageRegion], spacing_meters: float):
        if spacing_meters <= 0:
            raise ValueError("coverage grid spacing must be positive")
        self.path = Path(path)
        self.spacing_meters = float(spacing_meters)
        region_values = list(regions)
        self.regions = {region.region_id: region for region in region_values}
        if len(self.regions) != len(region_values):
            raise ValueError("coverage region IDs must be unique")
        if not self.regions:
            raise ValueError("coverage tracker requires at least one region")
        self._grids = {region_id: self._grid(region) for region_id, region in self.regions.items()}
        self._state = self._load()
        self._initialize_regions()

    def next_cells(self, count: int) -> list[CoverageCell]:
        if count <= 0:
            return []
        cells = [self._cell_from_pending(item) for item in self._state["pending"][:count]]
        selected = {(cell.region_id, cell.index) for cell in cells}
        while len(cells) < count:
            region_id = self._next_region_id()
            if region_id is None:
                break
            region_state = self._state["regions"][region_id]
            index = self._permuted_index(region_id, int(region_state["cursor"]))
            region_state["cursor"] = int(region_state["cursor"]) + 1
            cell = self._cell(region_id, index)
            key = (cell.region_id, cell.index)
            if key in selected:
                continue
            selected.add(key)
            cells.append(cell)
            self._state["pending"].append(asdict(cell))
        self._save()
        return cells

    def record(self, cell: CoverageCell, outcome: str, pano_id: str | None = None) -> None:
        region_state = self._state["regions"][cell.region_id]
        outcomes = region_state.setdefault("outcomes", {})
        outcomes[outcome] = int(outcomes.get(outcome, 0)) + 1
        region_state["completed"] = int(region_state.get("completed", 0)) + 1
        region_state["last_pano_id"] = pano_id or ""
        self._state["pending"] = [
            item
            for item in self._state["pending"]
            if not (item["region_id"] == cell.region_id and int(item["index"]) == cell.index)
        ]
        if outcome in {"created", "already_exists", "metadata_repaired"}:
            self._state["consecutive_no_new"] = (
                0 if outcome == "created" else int(self._state.get("consecutive_no_new", 0)) + 1
            )
        elif outcome in {"duplicate_pano", "no_new", "no_panorama"}:
            self._state["consecutive_no_new"] = int(self._state.get("consecutive_no_new", 0)) + 1
        self._save()

    def snapshot(self) -> dict[str, Any]:
        totals: dict[str, int] = {}
        completed = 0
        cells = 0
        for region_id, state in self._state["regions"].items():
            cells += self._grids[region_id][2]
            completed += int(state.get("completed", 0))
            for outcome, value in state.get("outcomes", {}).items():
                totals[outcome] = totals.get(outcome, 0) + int(value)
        pano_hits = sum(totals.get(name, 0) for name in ("created", "already_exists", "metadata_repaired"))
        duplicate_hits = (
            totals.get("already_exists", 0)
            + totals.get("metadata_repaired", 0)
            + totals.get("duplicate_pano", 0)
        )
        pano_hits += totals.get("duplicate_pano", 0)
        return {
            "grid_cells": cells,
            "completed_cells": completed,
            "pending_cells": len(self._state["pending"]),
            "coverage_ratio": completed / cells if cells else 1.0,
            "duplicate_hit_ratio": duplicate_hits / pano_hits if pano_hits else 0.0,
            "consecutive_no_new": int(self._state.get("consecutive_no_new", 0)),
            "outcomes": totals,
            "state_path": str(self.path),
        }

    def _initialize_regions(self) -> None:
        state_regions = self._state.setdefault("regions", {})
        if state_regions and set(state_regions) != set(self.regions):
            raise ValueError("coverage region set changed since state was created")
        for region_id, region in self.regions.items():
            grid = self._grids[region_id]
            signature = self._signature(region)
            current = state_regions.get(region_id)
            if current and current.get("signature") != signature:
                raise ValueError(f"coverage region changed since state was created: {region_id}")
            state_regions.setdefault(
                region_id,
                {
                    "signature": signature,
                    "cursor": 0,
                    "completed": 0,
                    "total_cells": grid[2],
                    "outcomes": {},
                },
            )

    def _next_region_id(self) -> str | None:
        available = []
        for region_id, state in self._state["regions"].items():
            total = self._grids[region_id][2]
            cursor = int(state.get("cursor", 0))
            if cursor < total:
                available.append((cursor / total, region_id))
        return min(available)[1] if available else None

    def _grid(self, region: CoverageRegion) -> tuple[int, int, int]:
        lat_min, lat_max, lon_min, lon_max = region.bounds
        center_latitude = (lat_min + lat_max) / 2.0
        lat_step = self.spacing_meters / METERS_PER_LATITUDE_DEGREE
        longitude_scale = max(math.cos(math.radians(center_latitude)), 0.05)
        lon_step = self.spacing_meters / (METERS_PER_LATITUDE_DEGREE * longitude_scale)
        rows = max(1, math.ceil((lat_max - lat_min) / lat_step))
        columns = max(1, math.ceil((lon_max - lon_min) / lon_step))
        return rows, columns, rows * columns

    def _cell(self, region_id: str, index: int) -> CoverageCell:
        region = self.regions[region_id]
        rows, columns, total = self._grids[region_id]
        if not 0 <= index < total:
            raise IndexError(f"coverage cell index outside region: {region_id}/{index}")
        row, column = divmod(index, columns)
        lat_min, lat_max, lon_min, lon_max = region.bounds
        latitude = lat_min + (row + 0.5) * (lat_max - lat_min) / rows
        longitude = lon_min + (column + 0.5) * (lon_max - lon_min) / columns
        return CoverageCell(region_id, index, (latitude, longitude))

    def _cell_from_pending(self, item: Mapping[str, Any]) -> CoverageCell:
        return CoverageCell(
            str(item["region_id"]),
            int(item["index"]),
            tuple(map(float, item["location"])),
        )

    def _permuted_index(self, region_id: str, cursor: int) -> int:
        total = self._grids[region_id][2]
        digest = hashlib.sha256(region_id.encode()).digest()
        offset = int.from_bytes(digest[:8], "big") % total
        stride = max(1, int.from_bytes(digest[8:16], "big") % total)
        while math.gcd(stride, total) != 1:
            stride += 1
        return (offset + cursor * stride) % total

    def _signature(self, region: CoverageRegion) -> str:
        payload = json.dumps(
            {"bounds": region.bounds, "spacing_meters": self.spacing_meters},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def _load(self) -> dict[str, Any]:
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            loaded = {}
        except (json.JSONDecodeError, OSError) as exc:
            raise ValueError(f"invalid coverage state: {self.path}") from exc
        if loaded and loaded.get("version") != 1:
            raise ValueError(f"unsupported coverage state version: {loaded.get('version')}")
        return loaded or {"version": 1, "regions": {}, "pending": [], "consecutive_no_new": 0}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=self.path.parent,
            prefix=self.path.name,
            suffix=".tmp",
            delete=False,
        ) as handle:
            json.dump(self._state, handle, ensure_ascii=True, indent=2, sort_keys=True)
            handle.write("\n")
            temporary = Path(handle.name)
        try:
            temporary.replace(self.path)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
