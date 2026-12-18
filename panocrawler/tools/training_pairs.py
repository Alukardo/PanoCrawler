"""Build paired panorama training samples for GAN-style models.

Each valid geo-location pair produces two directional samples:
  A→B  and  B→A  (reverse direction, negated offsets).
"""

import csv
import itertools
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

import numpy as np
import yaml
from PIL import Image

from panocrawler.tools.scenes import identifier, loss_boundary
from panorama.config import PROJECT_ROOT, resolve_project_path
from panorama.sequence_store import ready_sequence_ids

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

TRAINING_PAIRS_CONFIG_FILE = "config/training.yaml"
TRAINING_PAIR_DEFAULTS: dict[str, Any] = {
    "distance_threshold": 0.00000001,
    "pair_selector_mode": "same_sequence_and_distance",
    "temp_dir": "temp",
    "prefix_int": "int",
    "prefix_out": "out",
    "prefix_ins": "ins",
}


def load_training_pairs_config(
    config_file: str | Path | None = None,
    project_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load training-pair settings from a dedicated YAML file.

    Project-level keys are still accepted as a legacy fallback, but the
    dedicated file wins when both are present.
    """
    project_cfg = {} if project_cfg is None else project_cfg
    config = dict(TRAINING_PAIR_DEFAULTS)
    for key in TRAINING_PAIR_DEFAULTS:
        if key in project_cfg:
            config[key] = project_cfg[key]

    if config_file is None:
        config_file = project_cfg.get("training_pairs_config_file", TRAINING_PAIRS_CONFIG_FILE)
    path = resolve_project_path(config_file)
    if not path.exists():
        return config

    with open(path, encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Training pairs config must be a YAML mapping: {path}")
    config.update(loaded)
    return config


# ── Load config ───────────────────────────────────────────────────────────────
_cfg = dict(TRAINING_PAIR_DEFAULTS)

# ── Paths ─────────────────────────────────────────────────────────────────────
SOURCE_DIR = PROJECT_ROOT / "images" / "pano"
METADATA_PATH = PROJECT_ROOT / "images" / "info.csv"
SEQUENCE_MANIFEST_PATH = PROJECT_ROOT / "images" / "sequence_manifest.csv"
OUT_DIR = resolve_project_path(_cfg.get("temp_dir", "temp"))
INPUT_DIR = OUT_DIR / "train_A"
OUTPUT_DIR = OUT_DIR / "train_B"
LABEL_DIR = OUT_DIR / "train_cond"

# 距离阈值：小于此值视为同位置（单位：度²）
DISTANCE_THRESHOLD = float(_cfg.get("distance_threshold", 0.00000001))  # default ≈ 11m at equator


LEGACY_SEARCH_POINT_ID = "unknown"


@dataclass(frozen=True)
class PanoramaRecord:
    pano_id: str
    lat: float
    lon: float
    heading: float | None = None
    pitch: float | None = None
    roll: float | None = None
    date: str | None = None
    search_point_id: str = LEGACY_SEARCH_POINT_ID
    step_index: int | None = None

    @classmethod
    def from_row(cls, row: dict[str, str | None]) -> "PanoramaRecord":
        pano_id = (row["pano_id"] or "").strip()
        if not pano_id:
            raise ValueError("missing pano_id")
        search_point_id = (row.get("search_point_id") or LEGACY_SEARCH_POINT_ID).strip() or LEGACY_SEARCH_POINT_ID
        return cls(
            pano_id=pano_id,
            lat=float((row["lat"] or "").strip()),
            lon=float((row["lon"] or "").strip()),
            heading=parse_optional_float(row.get("heading")),
            pitch=parse_optional_float(row.get("pitch")),
            roll=parse_optional_float(row.get("roll")),
            date=(row.get("date") or "").strip() or None,
            search_point_id=search_point_id,
            step_index=parse_optional_int(row.get("step_index")),
        )


def parse_optional_float(value: str | None) -> float | None:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    return float(value)


def parse_optional_int(value: str | None) -> int | None:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    return int(value)


class DistanceMetric(Protocol):
    def is_close(self, a: PanoramaRecord, b: PanoramaRecord) -> bool:
        ...


class SquaredDegreeDistance:
    def __init__(self, threshold: float):
        self.threshold = threshold

    def is_close(self, a: PanoramaRecord, b: PanoramaRecord) -> bool:
        d_lat = a.lat - b.lat
        d_lon = a.lon - b.lon
        return d_lat * d_lat + d_lon * d_lon < self.threshold


class PairSelector(Protocol):
    def select(self, records: Sequence[PanoramaRecord]) -> Iterable[tuple[PanoramaRecord, PanoramaRecord]]:
        ...


class AllPairsWithinDistance:
    def __init__(self, distance_metric: DistanceMetric):
        self.distance_metric = distance_metric

    def select(self, records: Sequence[PanoramaRecord]) -> Iterable[tuple[PanoramaRecord, PanoramaRecord]]:
        for a, b in itertools.combinations(records, 2):
            if self.distance_metric.is_close(a, b):
                yield a, b


class SameSequencePairSelector:
    """Yield all pairs that share a real ``search_point_id``.

    Sequence-aware crawl groups panoramas captured in the same session under a
    shared ``search_point_id``. Pairs drawn from the same group have:

    * identical lighting / weather (same drive),
    * identical camera rig (same calibration),
    * known temporal ordering,

    which makes them ideal positive samples for view-synthesis or NeRF-style
    training. Legacy rows (``search_point_id == "unknown"``) are excluded since
    we cannot guarantee same-session capture.

    An optional ``distance_metric`` can further filter to nearby pairs only;
    leave it ``None`` to keep every same-sequence pair.
    """

    def __init__(self, distance_metric: DistanceMetric | None = None):
        self.distance_metric = distance_metric

    def select(self, records: Sequence[PanoramaRecord]) -> Iterable[tuple[PanoramaRecord, PanoramaRecord]]:
        groups: dict[str, list[PanoramaRecord]] = {}
        for record in records:
            sid = record.search_point_id or LEGACY_SEARCH_POINT_ID
            if sid == LEGACY_SEARCH_POINT_ID:
                continue
            groups.setdefault(sid, []).append(record)

        for members in groups.values():
            if len(members) < 2:
                continue
            for a, b in itertools.combinations(members, 2):
                if self.distance_metric is not None and not self.distance_metric.is_close(a, b):
                    continue
                yield a, b


def make_pair_selector(
    mode: str,
    distance_metric: DistanceMetric,
) -> PairSelector:
    """Translate a ``pair_selector_mode`` config string into a concrete selector.

    Modes:
        * ``"all_within_distance"`` — original behaviour (default).
        * ``"same_sequence"``       — only same-session pairs, no distance filter.
        * ``"same_sequence_and_distance"`` — same-session pairs that also pass
          the distance check.
    """
    if mode == "all_within_distance":
        return AllPairsWithinDistance(distance_metric)
    if mode == "same_sequence":
        return SameSequencePairSelector(distance_metric=None)
    if mode == "same_sequence_and_distance":
        return SameSequencePairSelector(distance_metric=distance_metric)
    raise ValueError(f"Unknown pair_selector_mode: {mode!r}")


class SampleWriter(Protocol):
    def prepare(self) -> None:
        ...

    def write_pair(self, a: PanoramaRecord, b: PanoramaRecord, start_index: int) -> int:
        """Write samples for a pair and return the number of samples written."""
        ...


class CopyBidirectionalSampleWriter:
    def __init__(
        self,
        source_dir: Path,
        input_dir: Path,
        output_dir: Path,
        label_dir: Path,
        prefix_int: str,
        prefix_out: str,
        prefix_ins: str,
    ):
        self.source_dir = source_dir
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.label_dir = label_dir
        self.prefix_int = prefix_int
        self.prefix_out = prefix_out
        self.prefix_ins = prefix_ins

    def prepare(self) -> None:
        for d in [self.input_dir, self.output_dir, self.label_dir]:
            d.mkdir(parents=True, exist_ok=True)

    def write_pair(self, a: PanoramaRecord, b: PanoramaRecord, start_index: int) -> int:
        d_lat = a.lat - b.lat
        d_lon = a.lon - b.lon
        source = self.source_dir / f"{a.pano_id}.png"
        target = self.source_dir / f"{b.pano_id}.png"

        # Skip if either source file is missing
        if not source.exists():
            log.warning("Source file not found, skipping pair: %s", source.name)
            return 0
        if not target.exists():
            log.warning("Target file not found, skipping pair: %s", target.name)
            return 0

        source_bytes = source.read_bytes()
        target_bytes = target.read_bytes()

        # Forward pair: a → b
        (self.input_dir / f"{self.prefix_int}{start_index:05d}.png").write_bytes(source_bytes)
        (self.output_dir / f"{self.prefix_out}{start_index:05d}.png").write_bytes(target_bytes)
        (self.label_dir / f"{self.prefix_ins}{start_index:05d}.txt").write_text(f"{d_lat:.16f}\n{d_lon:.16f}\n")
        next_index = start_index + 1

        # Reverse pair: b → a
        (self.input_dir / f"{self.prefix_int}{next_index:05d}.png").write_bytes(target_bytes)
        (self.output_dir / f"{self.prefix_out}{next_index:05d}.png").write_bytes(source_bytes)
        (self.label_dir / f"{self.prefix_ins}{next_index:05d}.txt").write_text(f"{-d_lat:.16f}\n{-d_lon:.16f}\n")
        return 2


def remove_files_in_directory(dic: Path) -> None:
    """Remove regular files in a directory without recursing into subdirectories."""
    if not dic.exists():
        return
    for file_name in os.listdir(dic):
        file_path = dic / file_name
        if file_path.is_file():
            file_path.unlink()


def clean(dic: Path) -> None:
    """Remove all files in a directory without removing the directory itself."""
    remove_files_in_directory(dic)


def clean_output_dirs(dirs: Sequence[Path] = (INPUT_DIR, OUTPUT_DIR, LABEL_DIR)) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        clean(d)


def load_records(filename: Path) -> list[PanoramaRecord]:
    records: list[PanoramaRecord] = []
    with open(filename, encoding="utf-8") as csvfile:
        csv_reader = csv.DictReader(csvfile)
        for row_number, row in enumerate(csv_reader, start=2):
            try:
                records.append(PanoramaRecord.from_row(row))
            except (KeyError, TypeError, ValueError) as e:
                log.warning("Skipping invalid metadata row %d pano_id=%r: %s", row_number, row.get("pano_id"), e)
    return records


def screen_training_records(
    filename: Path, source: Path, manifest: Path, *, require_ready: bool,
    complete_metadata: Path | None = None,
) -> list[PanoramaRecord]:
    """Screen full sequences before selectors see any subset of their views."""
    records = load_records(filename)
    if require_ready:
        ready = ready_sequence_ids(manifest, minimum_count=3)
        records = [r for r in records if r.search_point_id in ready]
    groups = {r.search_point_id for r in records}
    complete = complete_metadata or manifest.parent / "info.csv"
    members = records
    if complete.is_file() and complete.resolve() != Path(filename).resolve():
        members = load_records(complete) + records
    rejected = set()
    seen = set()
    for record in members:
        group = record.search_point_id
        key = (group, record.pano_id)
        if group not in groups or group in rejected or key in seen:
            continue
        seen.add(key)
        path = source / (identifier(record.pano_id) + ".png")
        with Image.open(path) as image:
            if image.size != (1024, 512):
                raise ValueError("Unexpected panorama size during training screening")
            boundary = loss_boundary(np.asarray(image.convert("L")))
        if boundary["possible_blur_boundary"]:
            rejected.add(group)
    log.info("Excluded %d of %d training groups for blur", len(rejected), len(groups))
    return [r for r in records if r.search_point_id not in rejected]


def build_training_pairs(
    filename: Path,
    pair_selector: PairSelector | None = None,
    sample_writer: SampleWriter | None = None,
    *,
    project_config: dict[str, Any] | None = None,
    sequence_manifest_path: Path | None = None,
    source_dir: Path | None = None,
    output_dir: Path | None = None,
) -> int:
    """
    Generate paired training samples from panorama info CSV.

    Only pairs with the same location (distance < DISTANCE_THRESHOLD) are kept.
    Each valid pair produces two samples (A→B and B→A).

    Returns:
        Number of training pairs generated.
    """
    source = getattr(sample_writer, "source_dir", None) or source_dir or SOURCE_DIR
    records = screen_training_records(
        filename, source, sequence_manifest_path or SEQUENCE_MANIFEST_PATH,
        require_ready=pair_selector is None,
    )
    settings = _cfg if project_config is None else load_training_pairs_config(project_cfg=project_config)
    return _write_training_pairs(records, settings, source, output_dir, pair_selector, sample_writer)


def _write_training_pairs(
    records: list[PanoramaRecord], settings: dict[str, Any], source_dir: Path,
    output_dir: Path | None, pair_selector: PairSelector | None = None,
    sample_writer: SampleWriter | None = None,
) -> int:
    if pair_selector is None:
        mode = str(settings.get("pair_selector_mode", "all_within_distance"))
        threshold = float(settings.get("distance_threshold", DISTANCE_THRESHOLD))
        pair_selector = make_pair_selector(mode, SquaredDegreeDistance(threshold))
    if sample_writer is None:
        root = output_dir or OUT_DIR
        sample_writer = CopyBidirectionalSampleWriter(
            source_dir=source_dir or SOURCE_DIR,
            input_dir=root / "train_A",
            output_dir=root / "train_B",
            label_dir=root / "train_cond",
            prefix_int=str(settings.get("prefix_int", "int")),
            prefix_out=str(settings.get("prefix_out", "out")),
            prefix_ins=str(settings.get("prefix_ins", "ins")),
        )
    sample_writer.prepare()
    count = 0

    for a, b in pair_selector.select(records):
        count += sample_writer.write_pair(a, b, count)

    return count


def process_data(
    filename: Path,
    pair_selector: PairSelector | None = None,
    sample_writer: SampleWriter | None = None,
) -> int:
    """Backward-compatible wrapper for build_training_pairs."""
    return build_training_pairs(filename, pair_selector=pair_selector, sample_writer=sample_writer)


if __name__ == "__main__":
    records = screen_training_records(METADATA_PATH, SOURCE_DIR, SEQUENCE_MANIFEST_PATH, require_ready=True)
    clean_output_dirs()
    pairs = _write_training_pairs(records, _cfg, SOURCE_DIR, OUT_DIR)
    log.info("Training pairs generated: %d", pairs)
    log.info("Output: %s", INPUT_DIR.parent)
