"""Revalidate existing panorama groups with official Street View metadata.

The source CSV is never modified. Official metadata is cached as JSONL so a
Large audits can stop at the daily quota limit and resume without losing work.
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from panorama.official_streetview import OfficialStreetViewClient, redact_error
from panorama.quota import GoogleAPIQuotaExceededError
from panorama.official_streetview import StreetViewMetadata
from panorama.sequence_graph import build_verified_sequences, coordinate_distance_meters, distance_gate_accepts


def haversine_meters(a: tuple[float, float], b: tuple[float, float]) -> float:
    return coordinate_distance_meters(a, b)


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_jsonl_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            pano_id = item.get("requested_pano_id")
            if pano_id:
                cache[pano_id] = item
    return cache


def fetch_metadata(
    pano_ids: Iterable[str], cache_path: Path, *, max_live_requests: int | None = None,
    client: OfficialStreetViewClient | None = None,
) -> tuple[dict[str, dict[str, Any]], Counter]:
    cache = load_jsonl_cache(cache_path)
    stats: Counter = Counter(cached=len(cache))
    missing = [pano_id for pano_id in pano_ids if pano_id not in cache]
    if not missing or max_live_requests == 0:
        return cache, stats

    client = client or OfficialStreetViewClient()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as handle:
        for pano_id in missing:
            if max_live_requests is not None and stats["live"] >= max_live_requests:
                stats["request_cap"] += 1
                break
            try:
                official = client.get_metadata(pano_id)
                metadata = {
                    "panoId": official.pano_id,
                    "lat": official.lat,
                    "lng": official.lon,
                    "heading": official.heading,
                    "tilt": official.tilt,
                    "roll": official.roll,
                    "date": official.date,
                    "imageWidth": official.image_width,
                    "imageHeight": official.image_height,
                    "tileWidth": official.tile_width,
                    "tileHeight": official.tile_height,
                    "links": [
                        {"panoId": link.pano_id, "heading": link.heading}
                        for link in official.links
                    ],
                    "copyright": official.copyright,
                    "reportProblemLink": official.report_problem_link,
                }
                item = {
                    "requested_pano_id": pano_id,
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                    "ok": True,
                    "metadata": metadata,
                }
                stats["ok"] += 1
            except GoogleAPIQuotaExceededError:
                stats["quota_stop"] += 1
                break
            except Exception as exc:
                item = {
                    "requested_pano_id": pano_id,
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                    "ok": False,
                    "error": redact_error(exc),
                }
                stats["failed"] += 1
            handle.write(json.dumps(item, ensure_ascii=True) + "\n")
            handle.flush()
            cache[pano_id] = item
            stats["live"] += 1
            time.sleep(0.02)
    return cache, stats


def metadata_payload(cache: dict[str, dict[str, Any]], pano_id: str) -> dict[str, Any] | None:
    item = cache.get(pano_id)
    if not item or not item.get("ok"):
        return None
    return item.get("metadata")


def build_verified_graph(
    rows: list[dict[str, str]], cache: dict[str, dict[str, Any]], max_distance_m: float,
    conditional_max_distance_m: float = 15.0,
    link_heading_tolerance: float = 10.0,
    *,
    sequence_config: dict[str, Any] | None = None,
) -> tuple[dict[str, set[str]], list[dict[str, Any]], Counter]:
    values = {} if sequence_config is None else sequence_config
    row_by_id = {row["pano_id"]: row for row in rows if row.get("pano_id")}
    official: dict[str, StreetViewMetadata] = {}
    for pano_id in row_by_id:
        payload = metadata_payload(cache, pano_id)
        if payload is None:
            continue
        try:
            official[pano_id] = StreetViewMetadata.from_api(payload)
        except (KeyError, TypeError, ValueError):
            continue

    sequences = build_verified_sequences(
        official,
        min_length=3,
        max_length=max(3, len(official)),
        max_distance_m=max_distance_m,
        conditional_max_distance_m=conditional_max_distance_m,
        link_heading_tolerance=link_heading_tolerance,
        min_turn_angle=float(values.get("sequence_min_turn_angle", 120.0)),
        require_date=bool(values.get("sequence_require_date", True)),
        review_min_length=int(values.get("sequence_review_min_length", 2)),
    )
    selected_pairs = {
        frozenset((edge.pano_a, edge.pano_b))
        for sequence in sequences
        for edge in sequence.edges
    }
    link_sets: dict[str, set[str]] = {}
    for pano_id in row_by_id:
        metadata = metadata_payload(cache, pano_id)
        link_sets[pano_id] = {
            link.get("panoId") for link in (metadata or {}).get("links", []) if link.get("panoId")
        }

    evidence: list[dict[str, Any]] = []
    stats: Counter = Counter()
    graph: dict[str, set[str]] = {pano_id: set() for pano_id in row_by_id}
    for a, links in link_sets.items():
        for b in links:
            if b not in row_by_id or a >= b:
                continue
            mutual = a in link_sets.get(b, set())
            distance = haversine_meters(
                (float(row_by_id[a]["lat"]), float(row_by_id[a]["lon"])),
                (float(row_by_id[b]["lat"]), float(row_by_id[b]["lon"])),
            )
            ma, mb = metadata_payload(cache, a) or {}, metadata_payload(cache, b) or {}
            date_a, date_b = ma.get("date") or "", mb.get("date") or ""
            date_compatible = bool(date_a and date_b and date_a == date_b)
            selected = frozenset((a, b)) in selected_pairs
            headings_a = {
                link.get("panoId"): float(link.get("heading", 0.0))
                for link in ma.get("links", []) if link.get("panoId")
            }
            headings_b = {
                link.get("panoId"): float(link.get("heading", 0.0))
                for link in mb.get("links", []) if link.get("panoId")
            }
            distance_accepted = mutual and distance_gate_accepts(
                distance,
                headings_a.get(b, 0.0),
                headings_b.get(a, 0.0),
                max_distance_m=max_distance_m,
                conditional_max_distance_m=conditional_max_distance_m,
                heading_tolerance=link_heading_tolerance,
            )
            record = {
                "pano_a": a,
                "pano_b": b,
                "mutual_link": mutual,
                "distance_m": round(distance, 3),
                "date_a": date_a,
                "date_b": date_b,
                "date_compatible": date_compatible,
                "candidate_accepted": distance_accepted and date_compatible,
                "selected": selected,
            }
            evidence.append(record)
            if selected:
                graph[a].add(b)
                graph[b].add(a)
                stats["candidate_edges"] += 1
                stats["selected_edges"] += 1
            else:
                stats["rejected_edges"] += 1
    return graph, evidence, stats


def connected_components(graph: dict[str, set[str]]) -> list[list[str]]:
    components: list[list[str]] = []
    remaining = set(graph)
    while remaining:
        start = min(remaining)
        queue = deque([start])
        component: list[str] = []
        remaining.remove(start)
        while queue:
            node = queue.popleft()
            component.append(node)
            for neighbor in sorted(graph[node]):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    queue.append(neighbor)
        components.append(component)
    return components


def order_component(nodes: list[str], graph: dict[str, set[str]]) -> list[str]:
    endpoints = sorted(node for node in nodes if len(graph[node]) <= 1)
    current = endpoints[0] if endpoints else min(nodes)
    ordered, previous = [], None
    while current not in ordered:
        ordered.append(current)
        choices = sorted(graph[current] - ({previous} if previous else set()))
        if not choices:
            break
        previous, current = current, choices[0]
    return ordered


def write_group_mapping(
    output_dir: Path,
    rows: list[dict[str, str]],
    sequence_by_id: dict[str, tuple[str, int]],
    cache: dict[str, dict[str, Any]],
) -> tuple[int, int]:
    row_by_id = {row["pano_id"]: row for row in rows}
    original_groups: dict[str, list[str]] = defaultdict(list)
    corrected_groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        pano_id = row["pano_id"]
        original_groups[row.get("search_point_id") or "unknown"].append(pano_id)
        corrected_groups[sequence_by_id[pano_id][0]].append(pano_id)

    mapping_rows: list[dict[str, Any]] = []
    markdown = [
        "# Original-to-Corrected Group Mapping",
        "",
        "This report maps each original `search_point_id` to the verified groups",
        "produced from official bidirectional links, compatible dates, and the",
        "tiered distance gate. Open a group to inspect every member.",
        "",
    ]
    cross_original_groups: set[str] = set()
    split_original_groups = 0
    for original_id, pano_ids in original_groups.items():
        buckets: dict[str, list[str]] = defaultdict(list)
        for pano_id in pano_ids:
            buckets[sequence_by_id[pano_id][0]].append(pano_id)
        if len(buckets) > 1:
            split_original_groups += 1
        markdown.extend([
            f"## Original `{original_id}`",
            "",
            f"Original members: **{len(pano_ids)}**; corrected groups represented: **{len(buckets)}**.",
            "",
            "| Corrected group | Members from original | Corrected total | Dates | Review flag |",
            "|---|---:|---:|---|---|",
        ])
        for corrected_id, members in sorted(
            buckets.items(), key=lambda item: (-len(item[1]), item[0])
        ):
            corrected_members = corrected_groups[corrected_id]
            corrected_origins = {
                row_by_id[pano_id].get("search_point_id") or "unknown"
                for pano_id in corrected_members
            }
            cross_original = len(corrected_origins) > 1
            if cross_original:
                cross_original_groups.add(corrected_id)
            dates = sorted({
                (metadata_payload(cache, pano_id) or {}).get("date") or "missing"
                for pano_id in corrected_members
            })
            flag = "cross-original" if cross_original else ("singleton" if len(corrected_members) == 1 else "")
            markdown.append(
                f"| `{corrected_id}` | {len(members)} | {len(corrected_members)} | "
                f"{', '.join(dates)} | {flag} |"
            )
            original_steps = [row_by_id[pano_id].get("step_index", "") for pano_id in members]
            corrected_steps = [str(sequence_by_id[pano_id][1]) for pano_id in members]
            mapping_rows.append({
                "original_group": original_id,
                "original_group_size": len(pano_ids),
                "corrected_group": corrected_id,
                "members_from_original": len(members),
                "corrected_group_total_size": len(corrected_members),
                "corrected_group_origin_count": len(corrected_origins),
                "dates": ";".join(dates),
                "review_flag": flag,
                "pano_ids": ";".join(members),
                "original_steps": ";".join(original_steps),
                "corrected_steps": ";".join(corrected_steps),
            })
        markdown.extend(["", "<details>", "<summary>Member-level comparison</summary>", "", "| Pano ID | Original step | Corrected group | Corrected step | Date |", "|---|---:|---|---:|---|"])
        for pano_id in pano_ids:
            corrected_id, corrected_step = sequence_by_id[pano_id]
            date = (metadata_payload(cache, pano_id) or {}).get("date") or "missing"
            markdown.append(
                f"| `{pano_id}` | {row_by_id[pano_id].get('step_index', '')} | "
                f"`{corrected_id}` | {corrected_step} | {date} |"
            )
        markdown.extend(["", "</details>", ""])

    mapping_path = output_dir / "group_mapping.csv"
    fields = list(mapping_rows[0]) if mapping_rows else ["original_group", "corrected_group"]
    with mapping_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(mapping_rows)
    (output_dir / "GROUP_MAPPING.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return split_original_groups, len(cross_original_groups)


def write_outputs(
    output_dir: Path,
    rows: list[dict[str, str]],
    cache: dict[str, dict[str, Any]],
    graph: dict[str, set[str]],
    evidence: list[dict[str, Any]],
    fetch_stats: Counter,
    graph_stats: Counter,
    source_path: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    components = connected_components(graph)
    sequence_by_id: dict[str, tuple[str, int]] = {}
    multi = 0
    for index, nodes in enumerate(sorted(components, key=lambda value: (-len(value), min(value))), start=1):
        ordered = order_component(nodes, graph)
        sequence_id = f"verified-{index:05d}"
        if len(ordered) > 1:
            multi += 1
        for step, pano_id in enumerate(ordered):
            sequence_by_id[pano_id] = (sequence_id, step)

    corrected = output_dir / "info.corrected.csv"
    fieldnames = list(rows[0]) if rows else []
    with corrected.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for source in rows:
            row = dict(source)
            pano_id = row.get("pano_id", "")
            sequence_id, step = sequence_by_id[pano_id]
            row["search_point_id"] = sequence_id
            row["step_index"] = str(step)
            metadata = metadata_payload(cache, pano_id) or {}
            if metadata.get("lat") is not None:
                row["lat"] = metadata["lat"]
            if metadata.get("lng") is not None:
                row["lon"] = metadata["lng"]
            if metadata.get("heading") is not None:
                row["heading"] = metadata["heading"]
            if metadata.get("tilt") is not None:
                row["pitch"] = metadata["tilt"]
            if metadata.get("roll") is not None:
                row["roll"] = metadata["roll"]
            if metadata.get("date"):
                row["date"] = metadata["date"]
            writer.writerow(row)

    evidence_path = output_dir / "edge_evidence.csv"
    evidence_fields = list(evidence[0]) if evidence else ["pano_a", "pano_b"]
    with evidence_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=evidence_fields)
        writer.writeheader()
        writer.writerows(evidence)

    split_original_groups, cross_original_groups = write_group_mapping(
        output_dir, rows, sequence_by_id, cache
    )

    lengths = Counter(len(component) for component in components)
    summary = {
        "source": str(source_path),
        "rows": len(rows),
        "metadata_available": sum(metadata_payload(cache, row["pano_id"]) is not None for row in rows),
        "metadata_missing": sum(metadata_payload(cache, row["pano_id"]) is None for row in rows),
        "dates_recovered": sum(bool((metadata_payload(cache, row["pano_id"]) or {}).get("date")) for row in rows),
        "original_sequences": len({row.get("search_point_id") for row in rows}),
        "corrected_sequences": len(components),
        "corrected_multi_pano_sequences": multi,
        "corrected_singletons": lengths[1],
        "largest_corrected_sequence": max(lengths, default=0),
        "original_groups_split": split_original_groups,
        "corrected_groups_crossing_original_boundaries": cross_original_groups,
        "fetch": dict(fetch_stats),
        "graph": dict(graph_stats),
        "complete": all(metadata_payload(cache, row["pano_id"]) is not None for row in rows),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report = "\n".join([
        "# Existing Sequence Revalidation Summary",
        "",
        f"- Source: `{source_path}`",
        f"- Rows: {summary['rows']}",
        f"- Official metadata available: {summary['metadata_available']}",
        f"- Official metadata missing: {summary['metadata_missing']}",
        f"- Dates recovered: {summary['dates_recovered']}",
        f"- Original groups: {summary['original_sequences']}",
        f"- Corrected groups: {summary['corrected_sequences']}",
        f"- Corrected multi-pano sequences: {summary['corrected_multi_pano_sequences']}",
        f"- Corrected singletons: {summary['corrected_singletons']}",
        f"- Largest corrected sequence: {summary['largest_corrected_sequence']}",
        f"- Original groups split: {summary['original_groups_split']}",
        f"- Corrected groups crossing original boundaries: {summary['corrected_groups_crossing_original_boundaries']}",
        f"- Selected verified edges: {graph_stats['selected_edges']}",
        f"- Complete: {summary['complete']}",
        "",
        "The source CSV was not modified. A selected edge requires an official",
        "bidirectional metadata link, compatible dates, and a distance within the",
        "configured tiered distance gate. Branches are conservatively split.",
        "",
        "Manual review mapping: [GROUP_MAPPING.md](GROUP_MAPPING.md)",
        "Machine-readable mapping: [group_mapping.csv](group_mapping.csv)",
        "Four representative examples: [FOUR_EXAMPLES.md](FOUR_EXAMPLES.md)",
        "",
        "## Manual Image Review",
        "",
        "Generate a fresh contact sheet from newly downloaded official tiles before",
        "treating image evidence as part of this run. Existing images are not reused",
        "automatically because their provenance may belong to an earlier validation.",
        "",
    ])
    (output_dir / "REPORT.md").write_text(report, encoding="utf-8")
    return summary
