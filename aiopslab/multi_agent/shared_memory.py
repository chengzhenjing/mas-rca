"""Confirmed diagnosis rounds, history retrieval and LLM confidence calibration."""

import copy
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def _time(value):
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('Round times must include a timezone')
    return parsed.astimezone(timezone.utc)


def _score(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Every candidate needs confidence from 0 to 1')
    return value


def _root(candidate):
    result = {k: copy.deepcopy(candidate[k]) for k in ('component', 'system_level', 'fault_type')}
    component = result['component']
    if not isinstance(component, dict) or set(component) != {'namespace', 'kind', 'name'}:
        raise ValueError('Component requires namespace, kind and name')
    if component['namespace'] is not None and not isinstance(component['namespace'], str):
        raise ValueError('Invalid component namespace')
    if any(not isinstance(v, str) or not v.strip() for v in
           (component['kind'], component['name'], result['system_level'], result['fault_type'])):
        raise ValueError('Root cause labels must be nonempty strings')
    return result


def _metadata(context, services):
    if not isinstance(context, dict) or not context or not isinstance(services, dict):
        raise ValueError('Expected nonempty context and a service metadata mapping')
    for name, data in services.items():
        if not isinstance(name, str) or not name or not isinstance(data, dict):
            raise ValueError('Invalid service metadata')
        if not {'version', 'change_set'} <= set(data):
            raise ValueError('Each service needs version and change_set (null if unknown)')
        if data['version'] is not None and (not isinstance(data['version'], str) or not data['version'].strip()):
            raise ValueError('Service version must be a nonempty string or null')
        if data['change_set'] is not None and not isinstance(data['change_set'], list):
            raise ValueError('Service change_set must be an array or null')


def external_confirmation(workspace, ground_truth):
    """Freeze the highest-scoring candidate, then compare all three root cause fields."""
    candidates = workspace['candidates']
    if not candidates or workspace.get('assessment_error') or workspace.get('calibration_error'):
        raise ValueError('A successful diagnosis with scored candidates is required')
    for candidate in candidates.values():
        _score(candidate['confidence'])
    # Stable tie breaking does not inspect the ground truth.
    cid = min(candidates, key=lambda key: (-candidates[key]['confidence'], key))
    top = candidates[cid]
    prediction, truth = _root(top), _root(ground_truth)
    matches = {'component': prediction['component'] == truth['component'],
               'system_level': prediction['system_level'].strip().casefold() == truth['system_level'].strip().casefold(),
               'fault_type': prediction['fault_type'].strip().casefold() == truth['fault_type'].strip().casefold()}
    return {'top1': {'candidate_id': cid, **prediction, 'confidence': top['confidence']}, 'ground_truth': truth,
            'matches': matches, 'correct': all(matches.values()), 'tie_break': 'candidate_id'}


class SharedMemory:
    """Confirmed root causes and their context, stored in a local SQLite file."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as db:
            db.execute('CREATE TABLE IF NOT EXISTS rounds (round_id TEXT PRIMARY KEY, record TEXT NOT NULL)')

    def record_round(self, round_id, *, started_at, context, selected_roles, services, workspace, ground_truth):
        _metadata(context, services)
        if not isinstance(round_id, str) or not round_id.strip():
            raise ValueError('A nonempty round ID is required')
        if not isinstance(selected_roles, list) or not selected_roles or any(
                not isinstance(role, str) or not role for role in selected_roles):
            raise ValueError('Selected roles must be a nonempty list of role IDs')
        if len(selected_roles) != len(set(selected_roles)):
            raise ValueError('Selected roles must be unique')
        started = _time(started_at)
        recorded = datetime.now(timezone.utc)
        if recorded < started or started < _time(workspace['scope']['started_at']):
            raise ValueError('Round start must fall between deployment start and recording time')
        external_confirmation(workspace, ground_truth)
        record = {'round_id': round_id, 'started_at': started.isoformat(), 'recorded_at': recorded.isoformat(),
                  'context': context, 'selected_roles': selected_roles, 'services': services,
                  'ground_truth': _root(ground_truth)}
        # INSERT deliberately rejects duplicate round IDs rather than counting a replay twice.
        serialized = json.dumps(record, ensure_ascii=False, allow_nan=False)
        with sqlite3.connect(self.path) as db:
            db.execute('INSERT INTO rounds VALUES (?, ?)', (round_id, serialized))
        return json.loads(serialized)

    def query(self, *, context, services, before, limit=5):
        """Match context fields and at least one service with a known, identical version."""
        _metadata(context, services)
        cutoff = _time(before)
        if type(limit) is not int or limit < 1:
            raise ValueError('History limit must be a positive integer')
        with sqlite3.connect(self.path) as db:
            rows = db.execute('SELECT record FROM rounds').fetchall()
        matches = []
        for (serialized,) in rows:
            record = json.loads(serialized)
            if _time(record['recorded_at']) >= cutoff:
                continue
            if not all(key in record['context'] and record['context'][key] == value for key, value in context.items()):
                continue
            same_services = [name for name, data in services.items() if data['version'] is not None
                             and name in record['services']
                             and record['services'][name]['version'] == data['version']]
            if not same_services:
                continue
            same_changes = sum(services[name]['change_set'] is not None
                               and services[name]['change_set'] == record['services'][name]['change_set']
                               for name in same_services)
            record['retrieval'] = {'matched_services': same_services, 'matching_change_sets': same_changes}
            matches.append(record)
        matches.sort(key=lambda r: (len(r['retrieval']['matched_services']),
                                   r['retrieval']['matching_change_sets'], _time(r['recorded_at']), r['round_id']), reverse=True)
        return matches[:limit]

    def latest_services(self, *, context, before):
        """Last application snapshot for computing changes, independent of fault/version."""
        cutoff = _time(before)
        with sqlite3.connect(self.path) as db:
            records = [json.loads(row[0]) for row in db.execute('SELECT record FROM rounds')]
        records = [r for r in records if _time(r['recorded_at']) < cutoff
                   and all(r['context'].get(k) == v for k, v in context.items())]
        if not records:
            return None
        latest = max(records, key=lambda r: (_time(r['recorded_at']), r['round_id']))
        return {'round_id': latest['round_id'], 'services': latest['services']}


async def calibrate_workspace(workspace, *, round_id, started_at, context, services, experiences, llm_call):
    """Adjust scores using prior confirmed rounds; never change evidence or close gaps."""
    _metadata(context, services)
    cutoff = _time(started_at)
    if cutoff < _time(workspace['scope']['started_at']):
        raise ValueError('Diagnosis cannot start before its deployment')
    for node in workspace['candidates'].values():
        _score(node['confidence'])
    history = []
    for record in experiences:
        if _time(record['recorded_at']) >= cutoff or record['round_id'] == round_id:
            raise ValueError('Calibration can only use rounds confirmed before this diagnosis started')
        history.append({k: record[k] for k in ('round_id', 'context', 'selected_roles', 'ground_truth')} |
                       {'services': {name: {k: v for k, v in data.items() if k != 'snapshot'}
                                     for name, data in record['services'].items()}})
    result = copy.deepcopy(workspace)
    if not history:
        result['memory_calibration'] = {'method': 'none', 'round_ids': [], 'reason': 'No matching prior rounds'}
        return result
    payload = {'round_id': round_id, 'started_at': cutoff.isoformat(), 'context': context,
               'services': {name: {k: v for k, v in data.items() if k != 'snapshot'} for name, data in services.items()},
               'current': {'scope': workspace['scope'], 'candidates': list(workspace['candidates'].values()),
                           'evidence': {eid: {k: node[k] for k in ('source_ref', 'value', 'time_range')}
                                        for eid, node in workspace['evidence'].items() if node['kind'] == 'observed'},
                           'gaps': [{k: g[k] for k in ('id', 'candidate_id', 'missing_observation')} for g in workspace['gaps']]},
               'history': history}
    messages = [{'role': 'system', 'content':
        '你是跨轮共享记忆的置信度校准器。依据本轮共享证据、剩余缺口和此前已确认的诊断经验，调整每个现有候选的 confidence。'
        '当前轮真实根因尚未公布；history 中的真实根因仅属于过去，不能当成本轮事实。'
        '对比上下文、服务名称、version 和 change_set；同版本也可能存在不同故障，历史中只保存了外部确认的正确根因。'
        '不能只按过去出现频率或专家置信度均值打分；证据不足时保守，历史经验不能代替本轮观测。'
        '仅调整 confidence，不新增候选，不改写证据，不关闭缺口；保持所有候选且各输出一次，ID 逐字复用。'
        '为每个候选给简短依据及实际用到的历史 round_id（未用到可为空）。confidence 在0到1之间，不要求总和为1。'
        '只返回 JSON：{"candidates":[{"candidate_id":"已有候选ID","confidence":0.0,"reason":"简短依据","memory_round_ids":["历史轮次ID"]}]}'} ,
        {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]
    data = json.loads(await llm_call(messages))
    if not isinstance(data, dict) or set(data) != {'candidates'} or not isinstance(data['candidates'], list):
        raise ValueError('Calibration requires a candidate array')
    known_rounds, seen = {r['round_id'] for r in experiences}, set()
    for item in data['candidates']:
        if not isinstance(item, dict) or set(item) != {'candidate_id', 'confidence', 'reason', 'memory_round_ids'}:
            raise ValueError('Malformed calibration candidate')
        cid = item['candidate_id']
        if not isinstance(cid, str) or cid not in result['candidates'] or cid in seen:
            raise ValueError('Calibration must refer to each existing candidate exactly once')
        seen.add(cid)
        _score(item['confidence'])
        refs = item['memory_round_ids']
        if not isinstance(refs, list) or any(not isinstance(r, str) for r in refs) or len(refs) != len(set(refs)) or not set(refs) <= known_rounds:
            raise ValueError('Calibration must cite existing unique memory round IDs')
        if not isinstance(item['reason'], str) or not item['reason'].strip():
            raise ValueError('Calibration requires an explanation')
        node = result['candidates'][cid]
        node['calibration'] = {'confidence_before': node['confidence'], 'reason': item['reason'], 'memory_round_ids': refs}
        node['confidence'] = item['confidence']
    if seen != set(result['candidates']):
        raise ValueError('Calibration must include every candidate exactly once')
    result['memory_calibration'] = {'method': 'llm', 'round_ids': [r['round_id'] for r in experiences]}
    return result
