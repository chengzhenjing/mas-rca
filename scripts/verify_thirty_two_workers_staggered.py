#!/usr/bin/env python3
"""Run staggered zero-LLM smoke tests on 32 isolated clusters."""

from __future__ import annotations

import concurrent.futures
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import yaml

BASE = Path('/home/aiopslab-test')
PROJECT = BASE / 'AIOpsLab'
WORK = BASE / 'parallel-smoke-32-retry'
CONFIG = PROJECT / '.parallel/local_workers.yaml'
PRINT_LOCK = threading.Lock()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_worker(index: int, worker: dict) -> dict:
    worker_id = worker['id']
    cluster = worker['cluster']
    root = WORK / worker_id
    cwd = root / 'cwd'
    cwd.mkdir(parents=True, exist_ok=True)
    log_path = root / 'smoke.log'
    env = os.environ.copy()
    env.update({
        'KUBECONFIG': worker['kubeconfig'],
        'AIOPSLAB_CLUSTER': cluster,
        'AIOPSLAB_PROMETHEUS_PORT': str(worker['prometheus_port']),
        'AIOPSLAB_JAEGER_PORT': str(worker['jaeger_port']),
        'PYTHONPATH': str(PROJECT),
        'PYTHONUNBUFFERED': '1',
        'XDG_CACHE_HOME': str(root / '.cache'),
    })
    command = [
        str(PROJECT / 'venv/bin/python'), '-m', 'pytest',
        str(PROJECT / 'tests/integration/smoke_test.py'), '-q', '-s',
        '-o', f'cache_dir={root / ".pytest_cache"}',
    ]
    record = {
        'worker_id': worker_id,
        'cluster': cluster,
        'start_delay_seconds': index * 5,
        'started_at': now(),
        'log': str(log_path),
    }
    try:
        time.sleep(index * 5)
        record['started_at'] = now()
        with PRINT_LOCK:
            print(f'START {worker_id} on {cluster}', flush=True)
        with log_path.open('w', encoding='utf-8') as log:
            process = subprocess.run(
                command, cwd=cwd, env=env,
                stdout=log, stderr=subprocess.STDOUT,
                timeout=1800, check=False,
            )
        record['returncode'] = process.returncode
        record['status'] = 'passed' if process.returncode == 0 else 'failed'
    except subprocess.TimeoutExpired:
        record['returncode'] = None
        record['status'] = 'failed'
        record['error'] = 'Smoke test timed out after 1800 seconds'
    finally:
        try:
            cleanup = subprocess.run(
                [
                    'kubectl', '--kubeconfig', worker['kubeconfig'],
                    'delete', 'namespace', 'test-hotel-reservation',
                    '--ignore-not-found', '--wait=false', '--request-timeout=15s',
                ],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=45, check=False,
            )
            record['cleanup_returncode'] = cleanup.returncode
        except subprocess.TimeoutExpired:
            record['cleanup_returncode'] = None
    record['finished_at'] = now()
    with PRINT_LOCK:
        print(f"END {worker_id} on {cluster}: {record['status']}", flush=True)
    return record


def main() -> int:
    workers = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))['workers']
    assert len(workers) == 32
    WORK.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        records = list(pool.map(lambda item: run_worker(*item), enumerate(workers)))
    passed = sum(record['status'] == 'passed' for record in records)
    payload = {'total': len(records), 'passed': passed, 'records': records}
    (WORK / 'summary.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8',
    )
    print(json.dumps({'total': len(records), 'passed': passed}, indent=2), flush=True)
    return 0 if passed == len(records) else 1


if __name__ == '__main__':
    raise SystemExit(main())
