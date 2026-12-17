"""Bounded acquisition launcher for a frozen PanoCrawler release."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import dotenv_values
from PIL import Image

from panocrawler.tools.scene_package import (
    blur_exclusions,
    build_reviews,
    load_capture_pins,
    project_provider,
    verify_package,
)
from panocrawler.tools.scenes import identifier


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def check_release(root: Path, service: dict) -> dict:
    manifest = json.loads((root / 'release-manifest.json').read_text())
    for record in manifest['files']:
        path = root / record['path']
        if path.is_symlink() or digest(path) != record['sha256']:
            raise ValueError('release_file_identity_changed')
    runtime = json.loads(Path(service['runtime_lock']).read_text())
    actual = {name: importlib.metadata.version(name) for name in runtime['packages']}
    if actual != runtime['packages'] or sys.version.split()[0] != runtime['python_version']:
        raise ValueError('runtime_version_changed')
    return {'release_sha256': digest(root / 'release-manifest.json'), 'runtime': runtime}


def resolve_seed(request: dict, service: dict) -> tuple[float, float]:
    source = Path(service['seed_metadata'])
    if digest(source) != service['seed_metadata_sha256']:
        raise ValueError('seed_dataset_changed')
    matched = [row for row in read_rows(source) if row['pano_id'] == request['seed_pano_id']]
    if len(matched) != 1:
        raise ValueError('seed_identity_missing_or_ambiguous')
    return float(matched[0]['lat']), float(matched[0]['lon'])


def export_package(source: Path, job: Path, request: dict, binding: dict, *, sources=None) -> dict:
    # Publish only selected files. The raw API cache remains private to the job.
    data = job / 'dataset'
    data.mkdir(mode=0o700)
    (data / 'pano').mkdir()
    rows = read_rows(source / 'info.csv')
    sequences = read_rows(source / 'sequence_manifest.csv')
    edges = read_rows(source / 'sequence_edges.csv')
    ready = {row['sequence_id'] for row in sequences if row['status'] == 'ready'}
    members = [row for row in rows if row.get('search_point_id') in ready]
    selected_edges = [row for row in edges if row['sequence_id'] in ready]
    if not members or not selected_edges:
        raise ValueError('no_ready_sequence_for_delivery')
    from panorama.sequence_store import EDGE_FIELDS, MANIFEST_FIELDS
    info_fields = ['pano_id', 'lat', 'lon', 'heading', 'pitch', 'roll', 'date',
                   'search_point', 'search_point_id', 'step_index']
    for name, fields, records in (
        ('info.csv', info_fields, members),
        ('sequence_manifest.csv', MANIFEST_FIELDS, sequences),
        ('sequence_edges.csv', EDGE_FIELDS, selected_edges),
    ):
        with (data / name).open('x', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            for row in records:
                for field in fields:
                    value = row.get(field, '')
                    if re.search(r'[/\\?=]|AIza[\w-]{35}', value):
                        raise ValueError('non_public_table_value')
                writer.writerow(row)
    from panorama.quality import bottom_black_edge_ratio, sharpness_score
    image_records = []
    for row in members:
        name = identifier(row['pano_id']) + '.png'
        path = data / 'pano' / name
        shutil.copyfile(source / 'pano' / name, path)
        with Image.open(path) as image:
            if image.size != (1024, 512):
                raise ValueError('unexpected_panorama_grid')
            quality = {'width': image.width, 'height': image.height,
                       'laplacian_variance': sharpness_score(image),
                       'bottom_black_ratio': bottom_black_edge_ratio(image)}
        image_records.append({'pano_id': row['pano_id'], 'sequence_id': row['search_point_id'],
                              'step_index': int(row['step_index']), 'capture_date': row.get('date', ''),
                              'path': path.relative_to(data).as_posix(), 'sha256': digest(path),
                              'bytes': path.stat().st_size, 'quality': quality})
    project_provider(source / 'provider-metadata.json', data, image_records)
    public_request = {k: identifier(request[k]) for k in ('job_id', 'seed_pano_id') if k in request}
    for key in ('max_api_requests', 'max_seconds', 'max_candidate_panoramas'):
        if key in request:
            public_request[key] = int(request[key])
    result = {'schema_version': 1, 'scene_schema_version': 2, 'producer': 'PanoCrawler',
              'producer_release_sha256': binding['release_sha256'], 'runtime': binding['runtime'],
              'request': public_request, 'image_count': len(image_records), 'images': image_records,
              'ready_sequence_ids': sorted(ready), 'edge_count': len(selected_edges),
              'sequence_status': 'ready', 'orientation_mode': 'none',
              'quality_scope': 'image dimensions, whole-image sharpness and black-edge observations',
              'research_reference_status': 'awaiting_task_specific_review',
              'created_at': datetime.now(timezone.utc).isoformat(),
              'files': []}
    reviews = build_reviews(data, result, sources or {}, writing=True)
    result['blur_exclusions'] = blur_exclusions(reviews)
    if len(result['blur_exclusions']) == len(ready):
        result['research_reference_status'] = 'excluded_blur'
    result['files'] = [{'path': p.relative_to(data).as_posix(), 'sha256': digest(p),
                        'bytes': p.stat().st_size} for p in sorted(data.rglob('*')) if p.is_file()]
    write_json(data / 'acquisition-manifest.json', result)
    verify_package(data, binding['release_sha256'], sources)
    archive = job / 'acquisition-package.tar.gz'
    partial = job / 'acquisition-package.tar.gz.partial'
    with tarfile.open(partial, 'x:gz') as bundle:
        for path in sorted(data.rglob('*')):
            if path.is_file():
                bundle.add(path, arcname=path.relative_to(data).as_posix())
    partial.rename(archive)
    result['archive_sha256'] = digest(archive)
    result['archive_bytes'] = archive.stat().st_size
    return result


def run_request(root: Path, service: dict, request: dict, binding: dict) -> dict:
    job_id = request.get('job_id', '')
    if not re.fullmatch(r'[a-z][a-z0-9-]{2,70}', job_id):
        raise ValueError('invalid_job_id')
    if not 1 <= request.get('max_api_requests', 0) <= 500:
        raise ValueError('invalid_api_request_limit')
    if not 1 <= request.get('max_seconds', 0) <= 1800:
        raise ValueError('invalid_wall_time_limit')
    maximum = request.get('max_candidate_panoramas', 0)
    if not 3 <= maximum <= 20:
        raise ValueError('invalid_panorama_limit')
    jobs = Path(service['jobs_root'])
    job = jobs / job_id
    if job.exists():
        raise FileExistsError('existing_job_requires_recovery')
    latitude, longitude = resolve_seed(request, service)
    secret_file = Path(service['credential_file'])
    if secret_file.stat().st_mode & 0o077:
        raise ValueError('credential_file_permissions')
    key = dotenv_values(secret_file).get('GOOGLE_API_KEY')
    if not key:
        raise ValueError('google_api_key_missing')
    job.mkdir(parents=True, mode=0o700)
    data = job / 'collection'
    configuration = yaml.safe_load((root / 'config/core.yaml').read_text())
    usage = Path(service['usage_file'])
    usage.parent.mkdir(parents=True, exist_ok=True)
    today = datetime.now().date().isoformat()
    previous = json.loads(usage.read_text()).get(today, {}) if usage.exists() else {}
    used = sum(previous.get(name, 0) for name in ('search_requests', 'session_requests', 'tile_requests', 'metadata_requests'))
    configuration.update(images_root=str(data), google_api_usage_path=str(usage),
                         google_api_daily_quota=used + request['max_api_requests'],
                         google_api_daily_soft_limit=used + request['max_api_requests'],
                         official_metadata_cache_path=str(data / 'provider-metadata.json'),
                         tile_timeout=15, max_retries=1, min_delay=0.1, max_delay=0.1)
    sequence = yaml.safe_load((root / 'config/sequence.yaml').read_text())
    sequence.update(sequence_min_length=3, sequence_max_length=maximum,
                    sequence_candidate_limit=maximum)
    config_file = job / 'core.yaml'
    sequence_file = job / 'sequence.yaml'
    config_file.write_text(yaml.safe_dump(configuration))
    sequence_file.write_text(yaml.safe_dump(sequence))
    environment = dict(os.environ)
    environment.update(GOOGLE_API_KEY=key, PANOCRAWLER_IMAGES_ROOT=str(data),
                       PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE='1')
    for name in ('HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy'):
        environment[name] = service['proxy_url']
    command = [sys.executable, '-B', '-m', 'panocrawler', '--config', str(config_file),
               'sequence', '--sequence-config', str(sequence_file), '--location',
               str(latitude), str(longitude), '--target', '3', '--max-searches', '1']
    started = time.monotonic()
    try:
        result = subprocess.run(command, cwd=root, env=environment, capture_output=True,
                                text=True, timeout=request['max_seconds'])
    except subprocess.TimeoutExpired:
        report = {'job_id': job_id, 'status': 'collection_timed_out',
                  'elapsed_seconds': round(time.monotonic() - started, 2),
                  'producer_release_sha256': binding['release_sha256']}
        write_json(job / 'result.json', report)
        return report
    safe_output = result.stdout.replace(key, '<redacted>')
    safe_error = result.stderr.replace(key, '<redacted>')
    (job / 'acquisition.stdout.log').write_text(safe_output)
    (job / 'acquisition.stderr.log').write_text(safe_error)
    for log in (job / 'acquisition.stdout.log', job / 'acquisition.stderr.log'):
        log.chmod(0o600)
    usage_after = json.loads(usage.read_text()).get(today, {}) if usage.exists() else {}
    total = sum(usage_after.get(name, 0) for name in ('search_requests', 'session_requests', 'tile_requests', 'metadata_requests'))
    report = {'job_id': job_id, 'returncode': result.returncode,
              'elapsed_seconds': round(time.monotonic() - started, 2),
              'api_requests_used': total - used, 'api_request_limit': request['max_api_requests'],
              'producer_release_sha256': binding['release_sha256']}
    if result.returncode == 0:
        try:
            package = export_package(data, job, request, binding, sources=service.get('capture_sources'))
            report.update(status='collection_ready', image_count=package['image_count'],
                          blur_exclusions=package['blur_exclusions'],
                          edge_count=package['edge_count'], archive_sha256=package['archive_sha256'],
                          archive_bytes=package['archive_bytes'])
        except (ValueError, OSError, KeyError, TypeError) as error:
            report.update(status='collection_requires_review', reason=type(error).__name__)
    else:
        report.update(status='collection_failed', error_class='native_pipeline_failed')
    write_json(job / 'result.json', report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    trust = parser.add_mutually_exclusive_group()
    trust.add_argument('--service-config', type=Path)
    trust.add_argument('--capture-pins', type=Path, help='Independent source hashes for --verify-package')
    parser.add_argument('--verify-package', type=Path)
    parser.add_argument('--expected-release')
    parser.add_argument('--scene-review', type=Path)
    parser.add_argument('--selection-output', type=Path)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--request', type=Path)
    args = parser.parse_args()
    if args.scene_review or args.selection_output:
        if not (args.verify_package and args.scene_review and args.selection_output):
            parser.error('selection requires --verify-package, --scene-review and --selection-output')
    if args.verify_package:
        if not args.expected_release or args.request or args.verify:
            parser.error('--verify-package requires --expected-release and no collection action')
        pin_file = args.capture_pins or args.service_config
        sources = None
        if pin_file:
            sources = load_capture_pins(pin_file, args.verify_package, service_config=bool(args.service_config))
        result = verify_package(args.verify_package, args.expected_release, sources)
        if args.scene_review:
            from panocrawler.tools.scene_selection import write_selection

            result = write_selection(args.verify_package, result, args.scene_review, args.selection_output)
        print(json.dumps(result))
        return
    if not args.service_config:
        parser.error('--service-config required')
    root = Path(__file__).resolve().parent
    service = json.loads(args.service_config.read_text())
    binding = check_release(root, service)
    if args.verify:
        print(json.dumps({'status': 'deployment_verified', **binding}))
        return
    if args.request is None:
        raise ValueError('request_file_required')
    request = json.loads(args.request.read_text())
    lock_path = Path(service['lock_file'])
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(run_request(root, service, request, binding)))


if __name__ == '__main__':
    main()
