"""Conservative construction of inferred continuous Street View sequences."""

from __future__ import annotations

import hashlib
import math
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone

from .official_streetview import StreetViewMetadata

EARTH_RADIUS_METERS = 6_371_000.0


def coordinate_distance_meters(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Return great-circle distance between two ``(lat, lon)`` coordinates."""
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    value = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_METERS * math.asin(math.sqrt(value))


def haversine_meters(a: StreetViewMetadata, b: StreetViewMetadata) -> float:
    return coordinate_distance_meters((a.lat, a.lon), (b.lat, b.lon))


def bearing_degrees(a: StreetViewMetadata, b: StreetViewMetadata) -> float:
    lat1, lat2 = math.radians(a.lat), math.radians(b.lat)
    dlon = math.radians(b.lon - a.lon)
    y = math.sin(dlon) * math.cos(lat2)
    x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    return math.degrees(math.atan2(y, x)) % 360


def turn_angle_degrees(previous: StreetViewMetadata, current: StreetViewMetadata, following: StreetViewMetadata) -> float:
    incoming = bearing_degrees(current, previous)
    outgoing = bearing_degrees(current, following)
    return 180 - abs(abs(incoming - outgoing) - 180)


@dataclass(frozen=True)
class VerifiedEdge:
    pano_a: str
    pano_b: str
    distance_m: float
    heading_a_to_b: float
    heading_b_to_a: float
    date: str
    turn_angle: float | None = None


@dataclass(frozen=True)
class VerifiedSequence:
    sequence_id: str
    pano_ids: tuple[str, ...]
    edges: tuple[VerifiedEdge, ...]
    eligible: bool = True


def reciprocal_heading_error_degrees(heading_a_to_b: float, heading_b_to_a: float) -> float:
    expected_reverse = (heading_a_to_b + 180.0) % 360.0
    return abs((heading_b_to_a - expected_reverse + 180.0) % 360.0 - 180.0)


def distance_gate_accepts(
    distance_m: float,
    heading_a_to_b: float,
    heading_b_to_a: float,
    *,
    max_distance_m: float,
    conditional_max_distance_m: float | None,
    heading_tolerance: float,
) -> bool:
    if distance_m <= max_distance_m:
        return True
    return (
        conditional_max_distance_m is not None
        and distance_m <= conditional_max_distance_m
        and reciprocal_heading_error_degrees(heading_a_to_b, heading_b_to_a) <= heading_tolerance
    )


def stable_sequence_id(pano_ids: list[str]) -> str:
    digest = hashlib.sha256("\0".join(sorted(pano_ids)).encode()).hexdigest()[:16]
    return f"verified-{digest}"


def balanced_chunks(values: list[str], minimum: int, maximum: int) -> list[list[str]]:
    if len(values) < minimum:
        return []
    count = math.ceil(len(values) / maximum)
    base, remainder = divmod(len(values), count)
    sizes = [base + (1 if index < remainder else 0) for index in range(count)]
    if min(sizes) < minimum:
        return []
    chunks, offset = [], 0
    for size in sizes:
        chunks.append(values[offset : offset + size])
        offset += size
    return chunks


def build_verified_sequences(
    metadata: dict[str, StreetViewMetadata],
    *,
    min_length: int = 3,
    max_length: int = 20,
    max_distance_m: float = 12.0,
    conditional_max_distance_m: float | None = None,
    link_heading_tolerance: float = 10.0,
    min_turn_angle: float = 120.0,
    require_date: bool = True,
    review_min_length: int | None = None,
) -> list[VerifiedSequence]:
    links = {pano_id: {link.pano_id: link.heading for link in item.links} for pano_id, item in metadata.items()}
    candidates: list[tuple[float, str, str]] = []
    for a, neighbors in links.items():
        for b in neighbors:
            if b not in metadata or a >= b or a not in links.get(b, {}):
                continue
            ma, mb = metadata[a], metadata[b]
            if require_date and (not ma.date or not mb.date):
                continue
            if ma.date != mb.date:
                continue
            distance = haversine_meters(ma, mb)
            if distance_gate_accepts(
                distance,
                links[a][b],
                links[b][a],
                max_distance_m=max_distance_m,
                conditional_max_distance_m=conditional_max_distance_m,
                heading_tolerance=link_heading_tolerance,
            ):
                candidates.append((distance, a, b))

    graph = {pano_id: set() for pano_id in metadata}
    distances: dict[frozenset[str], float] = {}
    for distance, a, b in sorted(candidates):
        if len(graph[a]) >= 2 or len(graph[b]) >= 2:
            continue
        graph[a].add(b)
        graph[b].add(a)
        distances[frozenset((a, b))] = distance

    # Reject sharp turns after the degree cap. Removing the longer incident
    # edge is deterministic and keeps the locally denser continuation.
    changed = True
    while changed:
        changed = False
        for node, neighbors in list(graph.items()):
            if len(neighbors) != 2:
                continue
            left, right = sorted(neighbors)
            if turn_angle_degrees(metadata[left], metadata[node], metadata[right]) >= min_turn_angle:
                continue
            drop = max((left, right), key=lambda value: distances[frozenset((node, value))])
            graph[node].remove(drop)
            graph[drop].remove(node)
            changed = True

    component_min_length = min_length if review_min_length is None else review_min_length
    if not 1 <= component_min_length <= min_length:
        raise ValueError("review_min_length must be between 1 and min_length")
    remaining = set(graph)
    components: list[list[str]] = []
    while remaining:
        start = min(remaining)
        queue, component = deque([start]), []
        remaining.remove(start)
        while queue:
            node = queue.popleft()
            component.append(node)
            for neighbor in graph[node]:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    queue.append(neighbor)
        if len(component) >= component_min_length:
            components.append(component)

    verified: list[VerifiedSequence] = []
    verified_at = datetime.now(timezone.utc).isoformat()
    del verified_at  # timestamp is applied by persistence, not graph identity
    for component in components:
        endpoints = sorted(node for node in component if len(graph[node]) == 1)
        current = endpoints[0] if endpoints else min(component)
        ordered, previous = [], None
        while current not in ordered:
            ordered.append(current)
            choices = sorted(graph[current] - ({previous} if previous else set()))
            if not choices:
                break
            previous, current = current, choices[0]
        chunks = [ordered] if len(ordered) < min_length else balanced_chunks(ordered, min_length, max_length)
        for chunk in chunks:
            edge_items = []
            for index, (a, b) in enumerate(zip(chunk, chunk[1:])):
                turn = None
                if 0 < index + 1 < len(chunk) - 1:
                    turn = turn_angle_degrees(metadata[a], metadata[b], metadata[chunk[index + 2]])
                edge_items.append(VerifiedEdge(
                    pano_a=a,
                    pano_b=b,
                    distance_m=distances[frozenset((a, b))],
                    heading_a_to_b=links[a][b],
                    heading_b_to_a=links[b][a],
                    date=metadata[a].date or "",
                    turn_angle=turn,
                ))
            verified.append(VerifiedSequence(
                stable_sequence_id(chunk), tuple(chunk), tuple(edge_items), len(chunk) >= min_length
            ))
    return sorted(verified, key=lambda item: item.sequence_id)
