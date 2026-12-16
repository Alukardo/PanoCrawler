"""Atomic image and metadata persistence shared by all download workflows."""

from __future__ import annotations

import csv
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Mapping

from PIL import Image

from panorama.search import Panorama

BASE_FIELDS = ["pano_id", "lat", "lon", "heading", "pitch", "roll", "date"]
DEFAULT_EXTRA_FIELDS = ["search_point", "search_point_id", "step_index"]
DEFAULTS = {"search_point": "", "search_point_id": "unknown", "step_index": ""}


class MetadataRepository:
    """Own the PNG/info.csv consistency boundary without sequence semantics."""

    def __init__(
        self,
        image_dir: Path,
        metadata_path: Path,
        *,
        extra_fields: list[str] | None = None,
    ):
        self.image_dir = Path(image_dir)
        self.metadata_path = Path(metadata_path)
        self.extra_fields = list(extra_fields or DEFAULT_EXTRA_FIELDS)

    @property
    def fieldnames(self) -> list[str]:
        existing = self._existing_fieldnames()
        extras = list(dict.fromkeys([*self.extra_fields, *existing]))
        return [*BASE_FIELDS, *(field for field in extras if field not in BASE_FIELDS)]

    def initialize(self) -> None:
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.metadata_path.exists():
            self._atomic_write({})

    def image_path(self, pano_id: str) -> Path:
        return self.image_dir / f"{pano_id}.png"

    def image_exists(self, pano_id: str) -> bool:
        path = self.image_path(pano_id)
        return path.is_file() and path.stat().st_size > 0

    def load_records(self) -> dict[str, dict[str, str]]:
        if not self.metadata_path.exists():
            return {}
        with self.metadata_path.open(encoding="utf-8", newline="") as handle:
            return {
                row["pano_id"]: {**DEFAULTS, **row}
                for row in csv.DictReader(handle)
                if row.get("pano_id")
            }

    def has_metadata(self, pano_id: str) -> bool:
        return pano_id in self.load_records()

    def build_record(
        self,
        panorama: Panorama,
        attributes: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        protected = set(BASE_FIELDS)
        attributes = dict(attributes or {})
        overlap = protected.intersection(attributes)
        if overlap:
            raise ValueError(f"metadata attributes cannot override core fields: {sorted(overlap)}")
        record: dict[str, object] = {
            "pano_id": panorama.pano_id,
            "lat": panorama.lat,
            "lon": panorama.lon,
            "heading": panorama.heading,
            "pitch": "" if panorama.pitch is None else panorama.pitch,
            "roll": "" if panorama.roll is None else panorama.roll,
            "date": panorama.date or "",
            **DEFAULTS,
            **attributes,
        }
        return record

    def persist_image(self, pano_id: str, image: Image.Image) -> Path:
        self.image_dir.mkdir(parents=True, exist_ok=True)
        final_path = self.image_path(pano_id)
        temp_path = self.image_dir / f".{pano_id}.download.tmp.png"
        try:
            image.save(temp_path, "PNG")
            if temp_path.stat().st_size <= 0:
                raise OSError(f"encoded image is empty: {pano_id}")
            temp_path.replace(final_path)
            return final_path
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise

    def upsert_metadata(self, record: Mapping[str, object]) -> None:
        records: dict[str, Mapping[str, object]] = self.load_records()
        pano_id = str(record.get("pano_id") or "")
        if not pano_id:
            raise ValueError("metadata record requires pano_id")
        self.extra_fields = list(
            dict.fromkeys([*self.extra_fields, *(field for field in record if field not in BASE_FIELDS)])
        )
        records[pano_id] = record
        self._atomic_write(records)

    def _existing_fieldnames(self) -> list[str]:
        if not self.metadata_path.exists():
            return []
        with self.metadata_path.open(encoding="utf-8", newline="") as handle:
            try:
                return next(csv.reader(handle))
            except StopIteration:
                return []

    def _atomic_write(self, records: Mapping[str, Mapping[str, object]]) -> None:
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        fields = self.fieldnames
        with NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=self.metadata_path.parent,
            prefix=self.metadata_path.name,
            suffix=".tmp",
            delete=False,
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows({field: row.get(field, "") for field in fields} for row in records.values())
            temp_path = Path(handle.name)
        try:
            temp_path.replace(self.metadata_path)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
