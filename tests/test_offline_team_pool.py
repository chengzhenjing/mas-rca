from datetime import datetime, timezone
import json

from scripts.simulate_team_pool import last_content, recover_content, project_pool
from aiopslab.diagnosis_label_adapter import load_policy


def raw_candidate(quote='observed fact'):
    return {'root_cause': {'component': {'namespace': 'ns', 'kind': 'Deployment', 'name': 'api'},
                          'system_level': 'Application', 'fault_type': 'Misconfiguration'},
            'evidence': [{'source_id': 'r:q1', 'observation': quote, 'relation': 'SUPPORTS'}],
            'evidence_gaps': [{'missing_observation': 'a discriminator', 'tool': 'kubectl_read',
                               'args': ['get', 'svc', 'api'], 'decision_impact': 'changes ranking',
                               'compare_with': {'system_level': 'Application', 'fault_type': 'Misconfiguration'}}],
            'raw_confidence': .7}


def tools():
    return {'r:q1': {'ok': True, 'output': 'observed fact',
                     'source': {'tool': 'kubectl_read', 'args': ['get', 'svc', 'api', '-n', 'ns']},
                     'time_range': {'start': '2026-01-01T00:00:00Z', 'end': '2026-01-01T00:00:01Z'},
                     'scope': {'namespace': 'ns', 'started_at': '2026-01-01T00:00:00Z'}}}


def test_structural_recovery_preserves_labels_confidence_and_quotations():
    c = raw_candidate(); raw = json.dumps({'candidates': [c]}) + '\n}'
    recovered, audit = recover_content(raw, tools(), 'ns', datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert len(recovered) == 1 and audit['status'] == 'recovered'
    assert recovered[0]['root_cause'] == c['root_cause']
    assert recovered[0]['raw_confidence'] == c['raw_confidence']
    assert recovered[0]['evidence'][0]['observation'] == c['evidence'][0]['observation']
    assert 'compare_with' not in recovered[0]['evidence_gaps'][0]


def test_recovery_never_fabricates_unsupported_quote_or_chooses_trailing_answer():
    recovered, _ = recover_content(json.dumps({'candidates': [raw_candidate('invented fact')]}),
                                    tools(), 'ns', datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert not recovered
    recovered, audit = recover_content(json.dumps({'candidates': [raw_candidate()]}) + '\n{}',
                                       tools(), 'ns', datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert not recovered and audit['status'] == 'ambiguous_trailing_object'


def test_trace_reader_ignores_reasoning_and_rejects_truncated_response():
    raw = json.dumps({'candidates': []})
    trace = '## LLM call 1\n\n### 输出 (finish_reason=stop)\n\n<details>\n```text\nsecret\n```\n</details>\n```json\n' + raw + '\n```\n'
    assert last_content(trace) == (raw, None)
    assert last_content(trace.replace(raw, raw + '\n… [截断，原长 15000 字符]'))[1] == 'truncated_content'


def test_pool_projection_cannot_use_unselected_experts_evidence():
    c = raw_candidate(); c['evidence_gaps'] = []
    outputs = {'r': {'candidates': [c]}}
    records = {
        'r': {'r:q1': {'ok': True, 'source': {'tool': 'kubectl_read', 'args': ['get', 'svc', 'api', '-n', 'ns', '-o', 'json']},
                        'output': json.dumps({'kind': 'Service', 'metadata': {'name': 'api'}, 'spec': {'ports': [{'port': 80, 'targetPort': 4321}]}})}},
        'other': {'other:q1': {'ok': True, 'source': {'tool': 'kubectl_read', 'args': ['get', 'deploy', 'api', '-n', 'ns', '-o', 'json']},
                                'output': json.dumps({'kind': 'Deployment', 'metadata': {'name': 'api'}, 'spec': {'template': {'spec': {'containers': [{'ports': [{'containerPort': 5678}]}]}}}})}}}
    only = project_pool(outputs, records, ['r'], 'plurality', load_policy())
    all_ = project_pool(outputs, records, ['r', 'other'], 'plurality', load_policy())
    assert only['adapter']['status'] == 'no_supported_rule'
    assert all_['adapter']['status'] == 'matched'
