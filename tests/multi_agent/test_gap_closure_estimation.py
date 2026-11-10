"""Test gap closure probability estimation from SharedMemory."""

import asyncio

from aiopslab.multi_agent.stop_adjust import _estimate_gap_stats
from aiopslab.multi_agent.tools import query_spec


def test_gap_closure_with_matching_evidence():
    """When historical gaps were closed by observed evidence, P_close should be high."""
    g_star = {'missing_observation': 'profile Pod 内容器的实际就绪状态与端口/探针配置'}
    experiences = [{
        'gaps': [
            {'missing_observation': 'profile Pod 容器就绪状态', 'args': []},
            {'missing_observation': 'profile Pod 的端口配置', 'args': []},
        ],
        'observed_evidence': {
            'e1': {'source_ref': {'query': query_spec(['get', 'pod', 'profile', '-o', 'yaml'])},
                   'value': 'ready: true'},
            'e2': {'source_ref': {'query': query_spec(['describe', 'pod', 'profile'])},
                   'value': 'Port: 8080/TCP'},
        }
    }]
    p_close, delta_p = asyncio.run(_estimate_gap_stats(g_star, experiences))
    # Both gaps closed (profile Pod appeared in queries): 2/2 = 1.0, clamped to 0.9
    assert p_close == 0.9 and delta_p == 0.15


def test_gap_closure_with_no_matching_evidence():
    """When gaps were not closed, P_close should be low."""
    g_star = {'missing_observation': 'Node资源压力指标'}
    experiences = [{
        'gaps': [
            {'missing_observation': 'Node 内存使用率', 'args': []},
            {'missing_observation': 'Node CPU 调度延迟', 'args': []},
        ],
        'observed_evidence': {
            'e1': {'source_ref': {'query': query_spec(['get', 'pod', '-A'])},
                   'value': 'profile 1/1 Running'},
        }
    }]
    p_close, delta_p = asyncio.run(_estimate_gap_stats(g_star, experiences))
    # No evidence matched the gap terms: 0/2 = 0.0, clamped to 0.1
    assert p_close == 0.1 and delta_p == 0.15


def test_gap_closure_partial_match():
    """Partial closure should give intermediate P_close."""
    g_star = {'missing_observation': 'Deployment副本数变化历史'}
    experiences = [{
        'gaps': [
            {'missing_observation': 'Deployment 副本数历史', 'args': []},
            {'missing_observation': 'HorizontalPodAutoscaler 扩缩容状态', 'args': []},
            {'missing_observation': 'Service endpoints 状态', 'args': []},
        ],
        'observed_evidence': {
            'e1': {'source_ref': {'query': query_spec(['get', 'deployment', '-o', 'wide'])},
                   'value': 'profile 2/2'},
            'e2': {'source_ref': {'query': query_spec(['get', 'hpa'])},
                   'value': 'profile 2 replicas'},
        }
    }]
    p_close, delta_p = asyncio.run(_estimate_gap_stats(g_star, experiences))
    # 2 out of 3 gaps closed: 2/3 = 0.67
    assert 0.6 < p_close < 0.7 and delta_p == 0.15


def test_gap_closure_no_gaps_in_history():
    """When no gaps recorded in history, use prior."""
    g_star = {'missing_observation': 'some observation'}
    experiences = [{'gaps': [], 'observed_evidence': {}}]
    p_close, delta_p = asyncio.run(_estimate_gap_stats(g_star, experiences))
    assert p_close == 0.40 and delta_p == 0.15  # cold-start prior


def test_gap_closure_no_experiences():
    """When no historical experiences, use prior."""
    g_star = {'missing_observation': 'some observation'}
    p_close, delta_p = asyncio.run(_estimate_gap_stats(g_star, []))
    assert p_close == 0.40 and delta_p == 0.15  # cold-start prior
