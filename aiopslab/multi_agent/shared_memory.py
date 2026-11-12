"""Confirmed diagnosis rounds, history retrieval and LLM confidence calibration."""

import copy
import json
import math
import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

from .evidence_workspace import _compact_payload, _id, _key, _short

# v2 stores compact service snapshots and truncated change values. v1 records
# remain readable as experience, but their versions/snapshots are not comparable.
SCHEMA_VERSION = 2
# Observation summaries per history round sent to the calibrator.
_HISTORY_OBSERVATIONS = 5
# Same guard as evidence_workspace: gaps must not ask for experiment control information.
_FORBIDDEN = re.compile(r'注入(?:的)?(?:目标|对象)|故障注入配置|标准答案|ground[ _-]?truth|'
                        r'injection[ _-]?target|faulty_service|expected_(?:system_level|fault_type)', re.I)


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


def _symptom_tokens(context, services, observations):
    """Lexical recall from symptoms/observations only, never historical root-cause labels."""
    text = str(context.get('symptom', '')) + ' ' + ' '.join(
        json.dumps(n.get('value', ''), ensure_ascii=False) for n in observations.values())
    # Resource identity is a secondary signal, not a proxy for the failure pattern.
    for name in sorted({str(context.get(k, '')) for k in ('application', 'namespace')} | set(services),
                       key=len, reverse=True):
        if name:
            text = re.sub(r'(?<!\w)' + re.escape(name) + r'(?!\w)', ' ', text, flags=re.I)
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text).lower()
    tokens = set(re.findall(r'[a-z0-9]+', text)) - {'the', 'a', 'is', 'and', 'in', 'to', 'of'}
    for phrase in re.findall(r'[\u4e00-\u9fff]+', text):
        tokens.update(phrase[i:i + 2] for i in range(max(1, len(phrase) - 1)))
    return tokens


def _symptom_similarity(query, document, documents):
    """IDF-weighted overlap; semantic applicability is checked separately by the reviewer."""
    union = query | document
    if not union:
        return 0.0
    weights = {t: 1 + math.log((len(documents) + 1) / (1 + sum(t in d for d in documents))) for t in union}
    return sum(weights[t] for t in query & document) / sum(weights.values())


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
                # Memory calibration is not a diagnosis role.
                if origin.get('agent_id') not in (None, 'memory_calibration', *roles):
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

        # Extract gaps with their missing_observation and compare_with fields
        gaps_summary = []
        for gap in workspace.get('gaps', []):
            gaps_summary.append({
                'id': gap['id'],
                'candidate_id': gap.get('candidate_id'),
                'missing_observation': gap.get('missing_observation', ''),
                'compare_with': gap.get('compare_with'),
                'args': gap.get('args', [])
            })

        record = {'round_id': round_id, 'started_at': started.isoformat(), 'recorded_at': recorded.isoformat(),
                  'schema_version': SCHEMA_VERSION,
                  'context': context, 'selected_roles': selected_roles, 'services': services,
                  'ground_truth': _root(ground_truth), 'effective_roles': effective_roles(workspace, ground_truth),
                  'observed_evidence': observed_evidence(workspace),
                  'gaps': gaps_summary}
        self._write_record(record)
        return copy.deepcopy(record)

    def query(self, *, context, services, before, limit=5, observations=None):
        """Rank failure manifestations first; application/resource identity only breaks ties."""
        _metadata(context, services)
        cutoff = _time(before)
        if type(limit) is not int or limit < 1:
            raise ValueError('History limit must be a positive integer')
        matches = []
        for record in self._records():
            if _time(record['recorded_at']) >= cutoff:
                continue
            same_services = sorted(services.keys() & record['services'].keys())
            comparable = record.get('schema_version') == SCHEMA_VERSION
            same_versions = [name for name in same_services if comparable
                             and services[name]['version'] is not None
                             and services[name]['version'] == record['services'][name]['version']]
            same_changes = sum(comparable and services[name]['change_set'] is not None
                               and services[name]['change_set'] == record['services'][name]['change_set']
                               for name in same_services)
            record['retrieval'] = {'matched_services': same_services, 'matching_versions': same_versions,
                                   'matching_change_sets': same_changes,
                                   'context_matches': sum(context.get(k) is not None and context[k] == record['context'].get(k)
                                                          for k in ('application', 'namespace'))}
            matches.append(record)
        query = _symptom_tokens(context, services, observations or {})
        documents = [_symptom_tokens(r['context'], r['services'], r.get('observed_evidence', {})) for r in matches]
        for record, document in zip(matches, documents):
            record['retrieval']['symptom_similarity'] = _symptom_similarity(query, document, documents)
            record['retrieval']['method'] = 'symptom_lexical_v1'
        matches.sort(key=lambda r: (r['retrieval']['symptom_similarity'], r['retrieval']['context_matches'],
                                   len(r['retrieval']['matching_versions']), r['retrieval']['matching_change_sets'],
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


async def calibrate_workspace(workspace, *, round_id, started_at, context, services, experiences, llm_call, tools=None):
    """Independently review current evidence, optionally assisted by applicable history.

    Review may propose missing candidates without history. Every new candidate and score change
    must cite current observations; historical references, when used, must be applicable.
    """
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
    comparable = [r for r in history if r['observed_evidence']]
    skipped = [r['round_id'] for r in history if not r['observed_evidence']]
    current_observations = observed_evidence(workspace)
    if not current_observations:
        result['memory_calibration'] = {'method': 'none', 'round_ids': [], 'history_without_evidence': skipped,
                                        'reason': 'No current observed evidence'}
        return result
    history = comparable
    payload, back = _compact_payload(workspace)
    alias = {real: short for short, real in back.items()}
    for item in payload['candidates']:
        node = workspace['candidates'][back[item['id']]]
        item['confidence'] = node['confidence']
        item['open_gaps'] = [alias[g] for g in node['gap_ids'] if g in alias]
        assessment = node.get('assessment', {})
        item['previous_assessment'] = {
            'reason': assessment.get('reason', ''),
            **{key: [alias[eid] for eid in assessment.get(key, []) if eid in alias]
               for key in ('supporting_evidence_ids', 'contradicting_evidence_ids')},
        }
    payload['round_id'], payload['context'] = round_id, context
    # History keeps a few observation summaries so the model compares evidence patterns, not just names.
    payload['history'] = [{
        'round_id': h['round_id'], 'context': h['context'], 'ground_truth': h['ground_truth'],
        'observations': [_short(n.get('value'), 160) for n in list(h['observed_evidence'].values())[:_HISTORY_OBSERVATIONS]],
    } for h in history]
    messages = [{'role': 'system', 'content':
        '你是本轮诊断的独立复核者。依据本轮共享观测、候选解释和开放缺口重新评估置信度，历史经验仅作辅助参考。'
        '当前轮真实根因尚未公布；history 中的真实根因仅属于过去，不能当成本轮事实。'
        '第一步：判断每条历史经验与本轮的相似度（症状、异常范围和观测模式），只有足够相似的历史才 applicable。'
        '相同服务名不等于相同故障。'
        '第二步：独立检查本轮推理中的证据遗漏、矛盾与不成立的推断；无历史或无适用历史时仍要复核，不必维持原分数，也不必强行改分。'
        'previous_assessment 是待复核的先前判断，不是新增事实；不得仅因先前判断或历史标签而提高置信度。'
        '本轮共享观测支持而现有候选遗漏的根因，可以在 new_candidates 中新增；'
        '新增候选必须至少引用一条本轮支持它的观测 E；没有本轮观测支持就不要新增。'
        '组件必须是本轮观测中出现的真实资源（Kind 用规范 API Kind，如 Deployment），不要照抄历史中本轮不存在的对象。'
        '第三步：对每个新增候选，列出本轮观测中支持和反驳它的证据，以及区分它与现有候选仍缺少的观测（gaps，可附只读 kubectl 参数）。'
        '第四步：综合支持证据、反驳证据、仍未关闭的缺口和相似历史，给新增候选和每个现有候选 confidence（0到1）。'
        '缺口越关键、支持越弱，置信度越低；历史相似只能作为辅助，不能替代本轮证据。'
        '改变现有候选置信度必须通过 evidence_ids 引用本轮观测，并解释哪一步推理需要修正；可同时引用开放缺口说明不确定性。'
        'memory_round_ids 仅在实际使用适用历史时填写，无适用历史可为空；不得引用不适用历史。'
        'ID 使用输入中的短 ID（C1、E1、GAP1），逐字复用；每个现有候选恰好输出一次。不强制置信度相加等于1。'
        '只返回 JSON：{"experiences":[{"round_id":"历史轮次ID","context_similarity":0.0,"applicable":false,"reason":"简短理由"}],'
        '"candidates":[{"candidate_id":"C1","confidence":0.0,"reason":"简短依据","evidence_ids":["E1"],"memory_round_ids":[]}],'
        '"new_candidates":[{"component":{"namespace":"命名空间或null","kind":"Deployment","name":"资源名"},'
        '"system_level":"层级","fault_type":"故障类型","confidence":0.0,"memory_round_ids":["历史轮次ID"],'
        '"supporting_evidence_ids":["E1"],"contradicting_evidence_ids":[],'
        '"gaps":[{"missing_observation":"仍缺少的观测","decision_impact":"补齐后如何影响判断","args":["get","deploy","x","-n","ns","-o","yaml"]}],'
        '"reason":"一句话依据"}]}'},
        {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}]
    if tools is not None:
        messages[0]['content'] += ('\n本轮注册的原生工具：' + json.dumps(tools, ensure_ascii=False) +
            '\n新增候选的 gaps 必须包含 tool，填注册工具名；args 按参数签名顺序填字符串数组。'
            '例如 {"tool":"exec_shell","args":["kubectl get pods"]}。禁止提出 kubectl_read。')
    data = json.loads(await llm_call(messages))
    if not isinstance(data, dict) or not {'experiences', 'candidates'} <= set(data) <= {'experiences', 'candidates', 'new_candidates'}:
        raise ValueError('Calibration requires experiences and candidates')
    if not isinstance(data['candidates'], list) or not isinstance(data.get('new_candidates', []), list):
        raise ValueError('Calibration candidates must be arrays')
    real = lambda v: back.get(v, v) if isinstance(v, str) else v
    similarities = _validate_similarities(current_observations, history, data['experiences'])
    applicable = {s['round_id'] for s in similarities if s['applicable']}
    audit = {'similarity_assessments': similarities, 'history_without_evidence': skipped,
             'round_ids': [r['round_id'] for r in history if r['round_id'] in applicable]}
    seen = set()
    for item in data['candidates']:
        if not isinstance(item, dict) or not {'candidate_id', 'confidence', 'reason', 'memory_round_ids'} <= set(item) \
                or set(item) - {'candidate_id', 'confidence', 'reason', 'memory_round_ids', 'evidence_ids'}:
            raise ValueError('Malformed calibration candidate')
        cid = real(item['candidate_id'])
        if not isinstance(cid, str) or cid not in result['candidates'] or cid in seen:
            raise ValueError('Calibration must refer to each existing candidate exactly once')
        seen.add(cid)
        _score(item['confidence'])
        refs = _round_refs(item['memory_round_ids'], applicable)
        if not isinstance(item['reason'], str) or not item['reason'].strip():
            raise ValueError('Calibration requires an explanation')
        node = result['candidates'][cid]
        evidence_ids = item.get('evidence_ids', [])
        if not isinstance(evidence_ids, list) or any(not isinstance(v, str) for v in evidence_ids):
            raise ValueError('Calibration evidence_ids must be an array of IDs')
        evidence_ids = [real(v) for v in evidence_ids]
        if len(evidence_ids) != len(set(evidence_ids)) or not set(evidence_ids) <= set(current_observations):
            raise ValueError('Calibration must cite unique current observed evidence IDs')
        if item['confidence'] != node['confidence'] and not evidence_ids:
            raise ValueError('Changed confidence must cite current observed evidence')
        node['calibration'] = {'confidence_before': node['confidence'], 'reason': item['reason'],
                               'memory_round_ids': refs, 'evidence_ids': evidence_ids,
                               'basis': 'memory_assisted' if refs else 'current_evidence'}
        node['confidence'] = item['confidence']
    if seen != set(workspace['candidates']):
        raise ValueError('Calibration must include every candidate exactly once')
    added = [_add_memory_candidate(result, item, applicable, real, tools) for item in data.get('new_candidates', [])]
    result['memory_calibration'] = {**audit, 'method': 'llm', 'review_mode': 'independent_evidence_review',
                                    'added_candidate_ids': added, 'aliases': back}
    return result


def _round_refs(refs, applicable):
    if not isinstance(refs, list) or any(not isinstance(r, str) for r in refs) or len(refs) != len(set(refs)) \
            or not set(refs) <= applicable:
        raise ValueError('Calibration must cite existing unique applicable memory round IDs')
    return refs


def _add_memory_candidate(result, item, applicable, real, tools):
    """Add a candidate backed by this round's observations, with optional historical support."""
    keys = {'component', 'system_level', 'fault_type', 'confidence', 'memory_round_ids',
            'supporting_evidence_ids', 'contradicting_evidence_ids', 'gaps', 'reason'}
    if not isinstance(item, dict) or set(item) != keys:
        raise ValueError('Malformed new calibration candidate')
    root = {k: item[k] for k in ('component', 'system_level', 'fault_type')}
    key = _key(root)
    scope = result['scope']
    if scope is not None and key[0] not in (None, scope['namespace']):
        raise ValueError('New candidate is outside the deployment namespace')
    if any(_key(c) == key for c in result['candidates'].values()):
        raise ValueError('New candidate duplicates an existing candidate; calibrate it instead')
    _score(item['confidence'])
    refs = _round_refs(item['memory_round_ids'], applicable)
    observed = {eid for eid, n in result['evidence'].items() if n['kind'] == 'observed'}
    ids = {}
    for name in ('supporting_evidence_ids', 'contradicting_evidence_ids'):
        values = item[name]
        if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
            raise ValueError('Evidence references must be an array of IDs')
        ids[name] = [real(v) for v in values]
        if len(ids[name]) != len(set(ids[name])) or not set(ids[name]) <= observed:
            raise ValueError('New candidate must cite unique existing observed evidence IDs')
    if not ids['supporting_evidence_ids']:
        raise ValueError('New candidate needs supporting evidence from this round')
    if set(ids['supporting_evidence_ids']) & set(ids['contradicting_evidence_ids']):
        raise ValueError('One observation cannot both support and contradict a candidate')
    if not isinstance(item['reason'], str) or not item['reason'].strip():
        raise ValueError('New candidate requires an explanation')
    if not isinstance(item['gaps'], list):
        raise ValueError('New candidate gaps must be an array')
    cid = _id('candidate', [scope, key])
    gaps = []
    for gap in item['gaps']:
        if not isinstance(gap, dict) or set(gap) - {'missing_observation', 'decision_impact', 'args', 'tool'} \
                or any(not isinstance(gap.get(k), str) or not gap[k].strip() for k in ('missing_observation', 'decision_impact')):
            raise ValueError('New candidate gap needs missing_observation and decision_impact')
        args = gap.get('args', [])
        if not isinstance(args, list) or any(not isinstance(a, str) for a in args):
            raise ValueError('Gap args must be an array of strings')
        if _FORBIDDEN.search(gap['missing_observation'] + ' ' + ' '.join(args)):
            raise ValueError('Forbidden experiment control information')
        tool = gap.get('tool', 'kubectl_read')
        if tools is not None and tool not in {t['function']['name'] for t in tools}:
            raise ValueError('Gap must name a registered native tool')
        request = {'tool': tool, 'args': args, 'request_key': None}
        gid = _id('gap', [cid, request, re.sub(r'\s+', ' ', gap['missing_observation']).strip(), None])
        rid = _id('required', [scope, request, re.sub(r'\s+', ' ', gap['missing_observation']).strip()])
        if gid in {g['id'] for g in gaps}:
            continue
        gaps.append({'id': gid, 'candidate_id': cid, 'missing_observation': gap['missing_observation'], **request,
                     'priority': 'normal', 'required_observation_id': rid,
                     'proposals': [{'agent_id': 'memory_calibration', 'decision_impact': gap['decision_impact'],
                                    'execution': {'status': 'unverified', 'reason': 'Proposed during memory calibration'}}]})
        result['evidence'].setdefault(rid, {'id': rid, 'kind': 'required', 'request': request,
                                            'missing_observation': gap['missing_observation']})
    origin = {'agent_id': 'memory_calibration', 'memory_round_ids': refs}
    result['candidates'][cid] = {'id': cid, **copy.deepcopy(root), 'gap_ids': [g['id'] for g in gaps],
                                 'confidence': item['confidence'], 'origin': 'memory_calibration',
                                 'assessment': {**ids, 'reason': item['reason']},
                                 'calibration': {'confidence_before': None, 'reason': item['reason'],
                                                 'memory_round_ids': refs,
                                                 'evidence_ids': ids['supporting_evidence_ids'] + ids['contradicting_evidence_ids'],
                                                 'basis': 'memory_assisted' if refs else 'current_evidence'}}
    result['gaps'].extend(gaps)
    for name, relation in (('supporting_evidence_ids', 'SUPPORTS'), ('contradicting_evidence_ids', 'CONTRADICTS')):
        result['relations'].extend({'source': cid, 'target': eid, 'type': relation, 'asserted_by': [origin]}
                                   for eid in ids[name])
    result['relations'].extend({'source': cid, 'target': g['required_observation_id'], 'type': 'MISSING',
                                'asserted_by': [{**origin, 'gap_id': g['id']}]} for g in gaps)
    return cid
