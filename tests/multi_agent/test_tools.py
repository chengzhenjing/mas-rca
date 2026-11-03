import asyncio
import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest

from aiopslab.multi_agent.tools import _prepare_kubectl, check_gap, enrich_observation, query_spec

NS = 'test-social-network'
START = datetime(2026, 11, 3, 2, tzinfo=timezone.utc)
SCOPE = {'namespace': NS, 'started_at': START.isoformat()}


def record(output, args=None, end='2026-11-03T02:01:00+00:00'):
    return {'ok': True, 'output': output, 'source': {'tool': 'kubectl_read', 'args': args or ['get', 'events', '-n', NS]},
            'time_range': {'start': START.isoformat(), 'end': end}, 'scope': SCOPE}


def test_event_identity_uses_actual_record_time_and_keeps_different_events_separate():
    event = {'event_uid': 'event-1', 'observed_at': '2026-11-03T02:00:10Z', 'reason': 'ScalingReplicaSet',
             'message': 'Scaled user-service to zero', 'resource': {'kind': 'Deployment', 'name': 'user-service', 'uid': 'd1'}}
    other = {**event, 'event_uid': 'event-2', 'message': 'Started user-service'}
    output = json.dumps({'events_since': START.isoformat(), 'items': [event, other]})
    first = enrich_observation(record(output), event['message'])
    second = enrich_observation(record(output, end='2026-11-03T02:02:00+00:00'), event['message'])
    assert first['observation_id'] == second['observation_id']
    assert first['observed_time_range']['start'] == event['observed_at']
    assert first['observation_id'] != enrich_observation(record(output), other['message'])['observation_id']


def test_snapshot_fields_use_uid_version_and_path_instead_of_query_format():
    obj = {'kind': 'Deployment', 'metadata': {'uid': 'd1', 'resourceVersion': '20', 'namespace': NS, 'name': 'user-service'},
           'spec': {'replicas': 0, 'paused': False}}
    first = enrich_observation(record(json.dumps(obj), ['get', 'deploy', 'user-service', '-n', NS, '-o', 'json']), '"replicas": 0')
    second = enrich_observation(record(json.dumps({'kind': 'List', 'items': [obj]}), ['get', 'deployments', '-n', NS, '-o', 'json']), '"replicas": 0')
    assert first['observation_id'] == second['observation_id']
    assert first['source_ref']['field'] == '/spec/replicas'
    assert first['observed_time_range'] is None  # Immutable version, not a fabricated change timestamp.
    assert first['observation_id'] != enrich_observation(record(json.dumps(obj)), '"paused": false')['observation_id']
    obj['metadata']['resourceVersion'] = '21'
    assert first['observation_id'] != enrich_observation(record(json.dumps(obj)), '"replicas": 0')['observation_id']


def test_ambiguous_or_plain_observations_are_not_falsely_merged():
    r = record('NAME READY\nuser-service 0/0\nother-service 1/1', ['get', 'deployments', '-n', NS])
    a = enrich_observation(r, 'user-service 0/0')
    b = enrich_observation(r, 'other-service 1/1')
    assert a['observation_id'] != b['observation_id']
    later = {**r, 'time_range': {**r['time_range'], 'end': '2026-11-03T02:02:00Z'}}
    assert a['observation_id'] != enrich_observation(later, 'user-service 0/0')['observation_id']


def test_timestamped_log_records_merge_across_different_tail_queries():
    line = '[pod/user-service-1/user-service] 2026-11-03T02:00:10.123Z connection refused'
    a = enrich_observation(record(line, ['logs', 'pod/user-service-1', '-n', NS, '--tail=20']), 'connection refused')
    b = enrich_observation(record(line, ['logs', 'deploy/user-service', '-n', NS, '--tail=100']), 'connection refused')
    assert a['observation_id'] == b['observation_id']
    assert not a['coverage']['complete']


@pytest.mark.parametrize('output,status', [
    ('No resources found in test-social-network namespace.', 'available'),
    ('{"items": []}', 'available'), ('', 'unavailable'),
    ('[ERROR] Metrics API not available', 'unavailable'),
])
def test_gap_execution_distinguishes_absence_from_unavailable_data(output, status):
    reader = AsyncMock(return_value='$ kubectl get hpa\n' + output)
    gap = {'tool': 'kubectl_read', 'args': ['get', 'hpa'], 'missing_observation': '是否存在 HPA'}
    result = asyncio.run(check_gap(gap, NS, START, reader=reader))
    assert result['status'] == status
    assert result['scope'] == SCOPE


def test_ground_truth_and_forbidden_tools_are_never_executed():
    reader = AsyncMock()
    for missing, args, tool in [('请求注入目标', ['get', 'pods'], 'kubectl_read'),
                                ('读取配置', ['get', 'cm', 'injection-target'], 'kubectl_read'),
                                ('查看结果', ['get', 'pods'], 'unknown')]:
        result = asyncio.run(check_gap({'tool': tool, 'args': args, 'missing_observation': missing}, NS, START, reader=reader))
        assert result['status'] != 'available'
    reader.assert_not_awaited()
    with pytest.raises(ValueError):
        _prepare_kubectl(['get', 'networkchaos.chaos-mesh.org'], NS, START)


def test_query_aliases_normalize_without_erasing_selector_differences():
    assert query_spec(['get', 'deploy/user-service', '-n', NS, '-o=json']) == query_spec(
        ['get', 'deployment', 'user-service', '--output', 'json', '--namespace=' + NS])
    assert query_spec(['get', 'pods', '-l', 'app=a']) != query_spec(['get', 'pods', '-l', 'app=b'])
