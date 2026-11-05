"""Confirmed diagnosis rounds, history retrieval and LLM confidence calibration."""

import copy
import json
import math
import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

# v2 stores compact service snapshots and truncated change values. v1 records
# remain readable as experience, but their versions/snapshots are not comparable.
SCHEMA_VERSION = 2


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


def component_matches(prediction: dict, truth: dict) -> bool:
    """Component equality (namespace, kind, name), case-insensitive where appropriate."""
    if not isinstance(prediction, dict) or not isinstance(truth, dict):
        return False
    same_ns = (prediction.get('namespace') or '').strip().casefold() == (truth.get('namespace') or '').strip().casefold()
    same_kind = (prediction.get('kind') or '').strip().casefold() == (truth.get('kind') or '').strip().casefold()
    same_name = (prediction.get('name') or '').strip().casefold() == (truth.get('name') or '').strip().casefold()
    return same_ns and same_kind and same_name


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


def observed_evidence(workspace):
    """Keep observations and provenance, without candidate labels or expert judgments."""
    return {eid: {k: copy.deepcopy(node[k]) for k in
                  ('source_ref', 'value', 'time_range', 'scope', 'verification') if k in node}
            for eid, node in workspace['evidence'].items() if node['kind'] == 'observed'}


def effective_roles(workspace, ground_truth):
    """Roles that reported evidence supporting the confirmed root cause candidate."""
    truth = _root(ground_truth)
    ids = {cid for cid, c in workspace['candidates'].items()
           if c['component'] == truth['component'] and c['system_level'] == truth['system_level']
           and c['fault_type'] == truth['fault_type']}
    roles = []
    for edge in workspace.get('relations', []):
        if edge['source'] in ids and edge['type'] == 'SUPPORTS':
            for origin in edge.get('asserted_by', []):
                if origin.get('agent_id') and origin['agent_id'] not in roles:
                    roles.append(origin['agent_id'])
    return roles


def _services_summary(services):
    return {name: {k: v for k, v in data.items() if k != 'snapshot'} for name, data in services.items()}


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
    """One inspectable Markdown file per confirmed diagnosis round."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

    def _write_record(self, record):
        rid = record['round_id']
        slug = re.sub(r'[^A-Za-z0-9_.-]', '_', rid)[:80]
        suffix = hashlib.sha256(rid.encode()).hexdigest()[:12]
        path = self.path / f'{slug}_{suffix}.md'
        truth = record['ground_truth']
        component = truth['component']
        lines = [f'# 诊断经验：{rid}', '',
                 f"正确根因：{component['namespace'] or 'cluster'}/{component['kind']}/{component['name']} · "
                 f"{truth['system_level']} + {truth['fault_type']}", '',
                 '故障现象：' + str(record['context'].get('symptom', record['context'])), '',
                 '选定角色：' + ', '.join(record['selected_roles']), '',
                 '有效角色（支持正确根因）：' + (', '.join(record.get('effective_roles', [])) or '无'), '',
                 f"轮次开始：{record['started_at']}；确认写入：{record['recorded_at']}", '',
                 '## 服务版本与变更', '', '| 服务 | version | change set |', '|---|---|---|']
        for name, data in record['services'].items():
            changes = data['change_set']
            summary = '未知' if changes is None else ('无变化' if not changes else f'{len(changes)} 项变化')
            lines.append(f"| {name} | {data['version'] or '未知'} | {summary} |")
        lines += ['', f"实际观测：{len(record.get('observed_evidence', {}))} 条，来源和时间范围见下方。", '',
                  '## 结构化记录', '', '<!-- shared-memory-record -->', '```json',
                  json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), '```', '']
        # Exclusive creation prevents duplicate rounds and accidental replacement.
        with path.open('x') as handle:
            handle.write('\n'.join(lines))

    def _records(self):
        result = []
        marker = '<!-- shared-memory-record -->\n```json\n'
        for path in sorted(self.path.glob('*.md')):
            text = path.read_text()
            if marker not in text:
                raise ValueError(f'Missing structured memory record in {path}')
            result.append(json.loads(text.split(marker, 1)[1].split('\n```', 1)[0]))
        return result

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
                  'schema_version': SCHEMA_VERSION,
                  'context': context, 'selected_roles': selected_roles, 'services': services,
                  'ground_truth': _root(ground_truth), 'effective_roles': effective_roles(workspace, ground_truth),
                  'observed_evidence': observed_evidence(workspace)}
        self._write_record(record)
        return copy.deepcopy(record)

    def query(self, *, context, services, before, limit=5):
        """Coarse retrieval only; semantic symptom/evidence similarity is decided by an LLM."""
        _metadata(context, services)
        cutoff = _time(before)
        if type(limit) is not int or limit < 1:
            raise ValueError('History limit must be a positive integer')
        matches = []
        for record in self._records():
            if _time(record['recorded_at']) >= cutoff:
                continue
            if any(key in context and record['context'].get(key) != context[key]
                   for key in ('application', 'namespace')):
                continue
            same_services = sorted(services.keys() & record['services'].keys())
            if not same_services:
                continue
            comparable = record.get('schema_version') == SCHEMA_VERSION
            same_versions = [name for name in same_services if comparable
                             and services[name]['version'] is not None
                             and services[name]['version'] == record['services'][name]['version']]
            same_changes = sum(comparable and services[name]['change_set'] is not None
                               and services[name]['change_set'] == record['services'][name]['change_set']
                               for name in same_services)
            record['retrieval'] = {'matched_services': same_services, 'matching_versions': same_versions,
                                   'matching_change_sets': same_changes}
            matches.append(record)
        matches.sort(key=lambda r: (len(r['retrieval']['matching_versions']), r['retrieval']['matching_change_sets'],
                                   len(r['retrieval']['matched_services']), _time(r['recorded_at']), r['round_id']), reverse=True)
        return matches[:limit]

    def latest_services(self, *, context, before):
        """Last application snapshot for computing changes, independent of fault/version."""
        cutoff = _time(before)
        records = self._records()
        records = [r for r in records if _time(r['recorded_at']) < cutoff
                   and r.get('schema_version') == SCHEMA_VERSION
                   and all(r['context'].get(k) == v for k, v in context.items())]
        if not records:
            return None
        latest = max(records, key=lambda r: (_time(r['recorded_at']), r['round_id']))
        return {'round_id': latest['round_id'], 'services': latest['services']}


def _validate_similarities(current_evidence, history, items):
    """Check simplified similarity decisions (no evidence citations required)."""
    if not isinstance(items, list):
        raise ValueError('Similarity assessment requires an experience array')
    known = {r['round_id']: r for r in history}
    seen = set()
    for item in items:
        required_keys = {'round_id', 'context_similarity', 'applicable', 'reason'}
        if not isinstance(item, dict) or not required_keys <= set(item):
            raise ValueError('Malformed similarity assessment: missing required keys')
        rid = item['round_id']
        if not isinstance(rid, str) or rid not in known or rid in seen:
            raise ValueError('Similarity must assess each retrieved experience exactly once')
        seen.add(rid)
        _score(item['context_similarity'])
        if type(item['applicable']) is not bool or not isinstance(item['reason'], str) or not item['reason'].strip():
            raise ValueError('Similarity requires applicability and an explanation')
    if seen != set(known):
        raise ValueError('Similarity must include every retrieved experience exactly once')
    return items


async def calibrate_workspace(workspace, *, round_id, started_at, context, services, experiences, llm_call):
    """Compare history and calibrate in one LLM call; only applicable history may alter scores."""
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
                       {'services': _services_summary(record['services']),
                        'observed_evidence': record.get('observed_evidence', {})})
    result = copy.deepcopy(workspace)
    if not history:
        result['memory_calibration'] = {'method': 'none', 'round_ids': [], 'reason': 'No matching prior rounds'}
        return result
    comparable = [r for r in history if r['observed_evidence']]
    skipped = [r['round_id'] for r in history if not r['observed_evidence']]
    current_observations = observed_evidence(workspace)
    if not comparable or not current_observations:
        result['memory_calibration'] = {'method': 'none', 'round_ids': [], 'history_without_evidence': skipped,
                                        'reason': 'No comparable observed evidence'}
        return result
    history = comparable
    # Optimize payload: only send essential data to reduce token usage
    compact_candidates = [{
        'id': c['id'],
        'component': c['component'],
        'system_level': c['system_level'],
        'fault_type': c['fault_type'],
        'confidence': c['confidence'],
        'gap_count': len(c['gap_ids'])
    } for c in workspace['candidates'].values()]

    # Compact history: only send ground truth and essential context
    compact_history = [{
        'round_id': h['round_id'],
        'context': h['context'],
        'ground_truth': h['ground_truth'],
        'evidence_count': len(h['observed_evidence']) if isinstance(h['observed_evidence'], (list, dict)) else 0
    } for h in history]

    payload = {
        'round_id': round_id,
        'context': context,
        'current': {
            'candidates': compact_candidates,
            'evidence_count': len(current_observations),
            'gap_count': len(workspace['gaps'])
        },
        'history': compact_history
    }
    messages = [{'role': 'system', 'content':
        '你是跨轮共享记忆的置信度校准器。依据本轮候选状态和此前已确认的诊断经验，调整每个现有候选的 confidence。'
        '当前轮真实根因尚未公布；history 中的真实根因仅属于过去，不能当成本轮事实。'
        '先判断每条历史经验与本轮的相似度（context相似度和故障模式相似度），只有足够相似的历史才能用于校准。'
        '对于每个候选：如果历史中有相似情况下的确认根因，适当调整置信度；没有相似经验时保持原值。'
        '注意：相同服务名不等于相同故障；要比较具体症状、异常范围和证据模式。'
        '仅调整 confidence，不新增候选。每个候选输出一次，ID 逐字复用。'
        '只返回 JSON：{“experiences”:[{“round_id”:”历史轮次ID”,”context_similarity”:0.0,”applicable”:false,”reason”:”简短理由”}],'
        '”candidates”:[{“candidate_id”:”已有候选ID”,”confidence”:0.0,”reason”:”简短依据”,”memory_round_ids”:[“历史轮次ID”]}]}'} ,
        {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]
    data = json.loads(await llm_call(messages))
    if not isinstance(data, dict) or set(data) != {'experiences', 'candidates'} or not isinstance(data['candidates'], list):
        raise ValueError('Calibration requires experiences and candidates')
    similarities = _validate_similarities(current_observations, history, data['experiences'])
    applicable = {s['round_id'] for s in similarities if s['applicable']}
    audit = {'similarity_assessments': similarities, 'history_without_evidence': skipped,
             'round_ids': [r['round_id'] for r in history if r['round_id'] in applicable]}
    known_rounds, seen = applicable, set()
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
        if item['confidence'] != node['confidence'] and not refs:
            raise ValueError('Changed confidence must cite applicable similar history')
        node['calibration'] = {'confidence_before': node['confidence'], 'reason': item['reason'], 'memory_round_ids': refs}
        node['confidence'] = item['confidence']
    if seen != set(result['candidates']):
        raise ValueError('Calibration must include every candidate exactly once')
    if not applicable:
        result = copy.deepcopy(workspace)
        result['memory_calibration'] = {**audit, 'method': 'none', 'reason': 'No sufficiently similar history'}
        return result
    result['memory_calibration'] = {**audit, 'method': 'llm'}
    return result
