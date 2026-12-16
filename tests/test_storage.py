from __future__ import annotations

import csv

from panocrawler.core.storage import MetadataRepository


def test_load_records_backfills_legacy_fields(tmp_path):
    info_file = tmp_path / "info.csv"
    info_file.write_text(
        "pano_id,lat,lon,heading,pitch,roll,date,search_point\n"
        "old,1.0,2.0,90.0,0.0,0.0,2020-01,\n",
        encoding="utf-8",
    )
    records = MetadataRepository(tmp_path / "pano", info_file).load_records()
    assert records["old"]["search_point_id"] == "unknown"
    assert records["old"]["step_index"] == ""


def test_load_records_preserves_existing_sequence_fields(tmp_path):
    info_file = tmp_path / "info.csv"
    info_file.write_text(
        "pano_id,lat,lon,heading,pitch,roll,date,search_point,search_point_id\n"
        "seq,1.0,2.0,90.0,0.0,0.0,2023-04,,anchor_pano\n",
        encoding="utf-8",
    )
    records = MetadataRepository(tmp_path / "pano", info_file).load_records()
    assert records["seq"]["search_point_id"] == "anchor_pano"


def test_legacy_csv_round_trip_persists_backfilled_fields(tmp_path):
    info_file = tmp_path / "info.csv"
    info_file.write_text(
        "pano_id,lat,lon,heading,pitch,roll,date,search_point\n"
        "old,1.0,2.0,90.0,0.0,0.0,2020-01,\n",
        encoding="utf-8",
    )
    repository = MetadataRepository(tmp_path / "pano", info_file)
    records = repository.load_records()
    repository.upsert_metadata(records["old"])
    rewritten = list(csv.DictReader(info_file.open(encoding="utf-8")))
    assert rewritten[0]["search_point_id"] == "unknown"
    assert rewritten[0]["date"] == "2020-01"
