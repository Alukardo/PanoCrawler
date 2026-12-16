import csv
import time
from pathlib import Path

import pytest


from panorama.official_streetview import (
    OfficialStreetViewClient,
    StreetViewLink,
    StreetViewMetadata,
    redact_error,
)
from panorama.search import Panorama
from panorama.sequence_graph import build_verified_sequences, reciprocal_heading_error_degrees
from panorama.sequence_store import ready_sequence_ids, upsert_manifest, upsert_sequence_edges


class Response:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status_code = status
        self.headers = {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"request failed key=secret status={self.status_code}")

    def json(self):
        return self.payload


class Http:
    def __init__(self, metadata=None):
        self.posts = []
        self.gets = []
        self.metadata = metadata or {}

    def post(self, url, **kwargs):
        self.posts.append((url, kwargs))
        if url.endswith("createSession"):
            return Response({"session": "token", "expiry": str(int(time.time()) + 3600)})
        return Response({"panoIds": ["p1"]})

    def get(self, url, **kwargs):
        self.gets.append((url, kwargs))
        return Response(self.metadata)


class MemoryCache:
    def __init__(self):
        self.values = {}

    def get(self, pano_id):
        return self.values.get(pano_id)

    def put(self, pano_id, metadata):
        self.values[pano_id] = metadata


def metadata(pano_id, index, *, date="2025-01", links=()):
    return StreetViewMetadata(
        pano_id=pano_id,
        lat=index * 0.00009,
        lon=0.0,
        heading=0.0,
        tilt=90.0,
        roll=0.0,
        date=date,
        image_width=16384,
        image_height=8192,
        tile_width=512,
        tile_height=512,
        links=tuple(StreetViewLink(target, heading) for target, heading in links),
    )


def linear_metadata(count, *, date="2025-01"):
    values = {}
    for index in range(count):
        links = []
        if index:
            links.append((f"p{index - 1}", 180.0))
        if index + 1 < count:
            links.append((f"p{index + 1}", 0.0))
        values[f"p{index}"] = metadata(f"p{index}", index, date=date, links=links)
    return values


def test_official_client_reuses_session_token(monkeypatch):
    http = Http()
    monkeypatch.setattr("panorama.official_streetview.reserve_request", lambda _key: None)
    client = OfficialStreetViewClient("key", http=http, cache=MemoryCache())
    assert client.session_token() == "token"
    assert client.session_token() == "token"
    assert len(http.posts) == 1


def test_official_client_refreshes_expired_session(monkeypatch):
    http = Http()
    monkeypatch.setattr("panorama.official_streetview.reserve_request", lambda _key: None)
    client = OfficialStreetViewClient("key", http=http, cache=MemoryCache())
    client.session_token()
    client._expiry = 0
    client.session_token()
    assert len(http.posts) == 2


def test_authorized_request_refreshes_rejected_token(monkeypatch):
    class RejectOnceHttp(Http):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def get(self, url, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return Response({}, 401)
            return Response({
                "panoId": "p1", "lat": 0, "lng": 0, "heading": 0, "tilt": 90, "roll": 0,
                "date": "2025-01", "imageWidth": 16384, "imageHeight": 8192, "links": [],
            })

    http = RejectOnceHttp()
    monkeypatch.setattr("panorama.official_streetview.reserve_request", lambda _key: None)
    client = OfficialStreetViewClient("key", http=http, cache=MemoryCache())
    assert client.get_metadata("p1").pano_id == "p1"
    assert http.calls == 2
    assert len([call for call in http.posts if call[0].endswith("createSession")]) == 2


def test_authorized_request_retries_429(monkeypatch):
    class RateLimitHttp(Http):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def post(self, url, **kwargs):
            if url.endswith("createSession"):
                return super().post(url, **kwargs)
            self.calls += 1
            if self.calls == 1:
                response = Response({}, 429)
                response.headers = {"Retry-After": "0"}
                return response
            return Response({"panoIds": ["p1"]})

    http = RateLimitHttp()
    monkeypatch.setattr("panorama.official_streetview.reserve_request", lambda _key: None)
    client = OfficialStreetViewClient("key", http=http, cache=MemoryCache())
    assert client.find_pano_ids([(0, 0)]) == ["p1"]
    assert http.calls == 2


def test_pano_ids_rejects_more_than_100_locations(monkeypatch):
    monkeypatch.setattr("panorama.official_streetview.reserve_request", lambda _key: None)
    client = OfficialStreetViewClient("key", http=Http(), cache=MemoryCache())
    with pytest.raises(ValueError, match="1 and 100"):
        client.find_pano_ids([(0.0, 0.0)] * 101)


def test_metadata_maps_tilt_to_panorama_pitch(monkeypatch):
    payload = {
        "panoId": "p1", "lat": 1, "lng": 2, "heading": 12.5, "tilt": 89.75, "roll": 359.5,
        "date": "2025-01", "imageWidth": 16384, "imageHeight": 8192,
        "tileWidth": 512, "tileHeight": 512, "links": [],
    }
    monkeypatch.setattr("panorama.official_streetview.reserve_request", lambda _key: None)
    item = OfficialStreetViewClient("key", http=Http(payload), cache=MemoryCache()).get_metadata("p1")
    pano = Panorama.from_official_metadata(item)
    assert pano.pitch == item.tilt == 89.75
    assert pano.heading == 12.5
    assert pano.roll == 359.5


def test_error_redaction_hides_api_key():
    assert "secret" not in redact_error("https://x.test?a=1&key=secret&panoId=p1")
    assert "key=<redacted>" in redact_error("https://x.test?key=secret")


def test_graph_accepts_mutual_same_date_linear_chain():
    sequences = build_verified_sequences(linear_metadata(4))
    assert len(sequences) == 1
    assert len(sequences[0].pano_ids) == 4
    assert len(sequences[0].edges) == 3


@pytest.mark.parametrize("reason", ["missing_date", "date_conflict", "one_way", "too_far"])
def test_graph_rejects_invalid_edges(reason):
    values = linear_metadata(3)
    if reason == "missing_date":
        values["p1"] = metadata("p1", 1, date=None, links=(("p0", 180), ("p2", 0)))
    elif reason == "date_conflict":
        values["p1"] = metadata("p1", 1, date="2024-01", links=(("p0", 180), ("p2", 0)))
    elif reason == "one_way":
        values["p1"] = metadata("p1", 1, links=(("p2", 0),))
    else:
        values["p1"] = metadata("p1", 10, links=(("p0", 180), ("p2", 0)))
    assert build_verified_sequences(values) == []


def test_graph_rejects_sharp_turn():
    values = linear_metadata(3)
    values["p2"] = StreetViewMetadata(**{**values["p2"].__dict__, "lat": values["p1"].lat, "lon": 0.00009})
    assert build_verified_sequences(values, min_turn_angle=120) == []


def test_graph_conditionally_accepts_reciprocal_link_beyond_normal_distance():
    values = linear_metadata(3)
    values["p2"] = metadata("p2", 2.28, links=(("p1", 180),))
    sequences = build_verified_sequences(
        values,
        conditional_max_distance_m=15,
        link_heading_tolerance=10,
    )
    assert len(sequences) == 1
    assert sequences[0].eligible
    assert max(edge.distance_m for edge in sequences[0].edges) > 12


def test_graph_rejects_conditional_edge_with_inconsistent_reverse_heading():
    values = linear_metadata(3)
    values["p2"] = metadata("p2", 2.28, links=(("p1", 140),))
    assert build_verified_sequences(values, conditional_max_distance_m=15) == []
    assert reciprocal_heading_error_degrees(0, 140) == 40


def test_graph_preserves_two_member_component_for_review_only():
    values = linear_metadata(2)
    sequences = build_verified_sequences(values, min_length=3, review_min_length=2)
    assert len(sequences) == 1
    assert len(sequences[0].pano_ids) == 2
    assert not sequences[0].eligible


def test_long_chain_is_balanced_into_valid_chunks():
    sequences = build_verified_sequences(linear_metadata(22), max_length=20)
    assert sorted(len(item.pano_ids) for item in sequences) == [11, 11]


def test_manifest_filters_only_ready_sequences(tmp_path):
    path = tmp_path / "manifest.csv"
    upsert_manifest("ready", 3, 3, "ready", path=path)
    upsert_manifest("partial", 3, 2, "partial", path=path)
    upsert_manifest("short", 2, 2, "ready", path=path)
    upsert_manifest("review", 2, 0, "insufficient_length", path=path)
    assert ready_sequence_ids(path, minimum_count=3) == {"ready"}


def test_edge_store_round_trips_verified_sequence(tmp_path):
    path = tmp_path / "edges.csv"
    sequence = build_verified_sequences(linear_metadata(3))[0]
    upsert_sequence_edges(sequence, path=path, verified_at="2026-01-01T00:00:00Z")
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert len(rows) == 2
    assert {row["sequence_id"] for row in rows} == {sequence.sequence_id}
    assert all(float(row["distance_m"]) <= 12 for row in rows)
