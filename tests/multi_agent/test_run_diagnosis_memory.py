"""--no-memory: memory=None must be accepted where run_diagnosis reads or writes shared memory."""
import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

run_diagnosis = pytest.importorskip('run_diagnosis')


def stub_orch():
    api = MagicMock()
    api.list_namespaced_deployment.return_value.items = []
    api.list_namespaced_pod.return_value.items = []
    api.list_namespaced_service.return_value.items = []
    api.api_client.sanitize_for_serialization = lambda items: items
    return SimpleNamespace(kubectl=SimpleNamespace(apps_v1_api=api, core_v1_api=api))


def test_collect_services_without_memory_has_no_baseline(monkeypatch):
    seen = {}
    monkeypatch.setattr(run_diagnosis, 'collect_service_metadata',
                        lambda *a, **k: seen.update(k) or {})
    run_diagnosis.collect_services(stub_orch(), 'ns', None, {'application': 'app'}, '2026-01-01T00:00:00+00:00')
    assert seen == {'previous': None, 'baseline_round_id': None}


def test_collect_services_with_memory_uses_latest_snapshot(monkeypatch):
    seen = {}
    monkeypatch.setattr(run_diagnosis, 'collect_service_metadata',
                        lambda *a, **k: seen.update(k) or {})
    memory = MagicMock()
    memory.latest_services.return_value = {'round_id': 'r1', 'services': {'svc': {}}}
    run_diagnosis.collect_services(stub_orch(), 'ns', memory, {'application': 'app'}, '2026-01-01T00:00:00+00:00')
    assert seen == {'previous': {'svc': {}}, 'baseline_round_id': 'r1'}


@pytest.mark.parametrize(('options', 'expected'), [
    ({}, 'system_layer'),
    ({'classification': 'system_layer'}, 'system_layer'),
    ({'classification': 'observability'}, 'observability'),
])
def test_run_problem_selects_catalog_even_with_saved_pool(tmp_path, monkeypatch, options, expected):
    pool_path = tmp_path / 'expert_pool.yaml'
    run_diagnosis.load_expert_pool(classification='fault_type').dump(pool_path)
    loader = MagicMock(wraps=run_diagnosis.load_expert_pool)
    monkeypatch.setattr(run_diagnosis, 'load_expert_pool', loader)
    monkeypatch.setattr(run_diagnosis, 'Orchestrator', MagicMock(side_effect=RuntimeError('skip deployment')))

    with pytest.raises(RuntimeError, match='skip deployment'):
        asyncio.run(run_diagnosis.run_problem(
            'incident', client=MagicMock(), provider='qwen', model='test', max_rounds=1,
            memory=MagicMock(), pool_path=pool_path, output_root=tmp_path, **options,
        ))

    loader.assert_called_once_with(classification=expected)
