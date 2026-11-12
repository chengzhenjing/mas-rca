import json

from aiopslab.diagnosis_label_adapter import Observation, adapt_labels, command_context
from scripts.replay_label_adapter import native_inputs, parse_action


ORIGINAL = {'system_level': 'Application', 'fault_type': 'Misconfiguration'}


def obs(name, command, value):
    return Observation(name, command, value if isinstance(value, str) else json.dumps(value))


def port_observations(target=4321, container=5678, deployment='api', namespace='ns'):
    return [obs('s', 'kubectl get svc api -n ns -o json', {
        'kind': 'Service', 'metadata': {'name': 'api', 'namespace': 'ns'},
        'spec': {'ports': [{'port': 80, 'targetPort': target}]}}),
        obs('d', f'kubectl get deploy {deployment} -n {namespace} -o json', {
            'kind': 'Deployment', 'metadata': {'name': deployment},
            'spec': {'template': {'spec': {'containers': [{'ports': [{'containerPort': container}]}]}}}})]


def test_arbitrary_ports_trigger_with_evidence_not_benchmark_names():
    r = adapt_labels(ORIGINAL, port_observations())
    assert r['adapted'] == {'system_level': 'Virtualization', 'fault_type': 'Misconfiguration'}
    assert {f['evidence_id'] for f in r['matches'][0]['facts']} == {'s', 'd'}


def test_valid_port_translation_and_unrelated_resources_do_not_trigger():
    for data in [port_observations(target=5678), port_observations(deployment='unrelated'),
                 port_observations(namespace='other')]:
        assert adapt_labels(ORIGINAL, data)['status'] == 'no_supported_rule'


def test_selected_component_is_preserved():
    r = adapt_labels(ORIGINAL, port_observations(), component={'name': 'other', 'namespace': 'ns'})
    assert not r['changed'] and r['proposal'] is None


def test_config_script_and_hypothesis_are_not_execution_evidence():
    data = [obs('script', 'kubectl get cm failure-admin-x -n ns -o yaml',
                "data:\n  script: db.dropUser('admin'); UserNotFound Authentication failed"),
            obs('thought', 'submit', 'UserNotFound Authentication failed')]
    assert adapt_labels(ORIGINAL, data, profile='compat')['proposal'] is None


def test_actual_user_not_found_is_compatibility_only():
    data = [obs('log', 'kubectl logs database-1234567890-abcde -n ns',
                'UserNotFound: Could not find user operator; Authentication failed')]
    assert not adapt_labels(ORIGINAL, data)['changed']
    r = adapt_labels(ORIGINAL, data, profile='compat')
    assert r['adapted']['fault_type'] == 'Network/Storage Issue'
    assert r['matches'][0]['rule_profile'] == 'compat'


def test_multiple_incompatible_mechanisms_abstain_without_score_oracle():
    data = port_observations() + [obs('log', 'kubectl logs database -n ns',
                                    'UserNotFound; Authentication failed')]
    r = adapt_labels(ORIGINAL, data, profile='compat')
    assert r['status'] == 'conflict' and r['adapted'] == ORIGINAL


def test_zero_requires_desired_state_and_observed_scale_event():
    state = obs('d', 'kubectl get deploy worker -n ns -o json', {
        'kind': 'Deployment', 'metadata': {'name': 'worker'}, 'spec': {'replicas': 0}})
    event = obs('e', 'kubectl get events -n ns',
                'Scaled down replica set worker-1234567890 from 3 to 0')
    assert adapt_labels(ORIGINAL, [state])['proposal'] is None
    assert adapt_labels(ORIGINAL, [state, event])['proposal']['fault_type'] == 'Operation Error'


def test_node_selector_requires_absence_not_just_pending():
    spec = obs('d', 'kubectl get deploy worker -n ns -o json', {
        'kind': 'Deployment', 'metadata': {'name': 'worker'},
        'spec': {'template': {'spec': {'nodeSelector': {'kubernetes.io/hostname': 'compute-z'}}}}})
    absent = obs('n', 'kubectl get nodes -l kubernetes.io/hostname=compute-z', 'No resources found')
    assert adapt_labels(ORIGINAL, [spec])['proposal'] is None
    assert adapt_labels(ORIGINAL, [spec, absent])['proposal']['fault_type'] == 'Dependency Problem'


def test_annotation_is_not_used_as_current_state():
    data = port_observations(target=5678)
    obj = json.loads(data[0].text)
    obj['metadata']['annotations'] = {'kubectl.kubernetes.io/last-applied-configuration':
                                    json.dumps({'spec': {'ports': [{'port': 80, 'targetPort': 9999}]}})}
    data[0] = obs('s', data[0].command, obj)
    assert adapt_labels(ORIGINAL, data)['proposal'] is None


def test_missing_submission_remains_invalid_despite_supported_mechanism():
    r = adapt_labels(None, port_observations())
    assert r['status'] == 'invalid_submission'
    assert r['adapted'] is None and r['proposal'] is not None and not r['changed']


def test_shell_text_is_parsed_not_executed_and_rejected_submit_is_not_accepted():
    assert parse_action('```\nsubmit(__import__("os").system("exit 99"))\n```') == (None, [])
    s = {'trace': [{'role': 'assistant', 'content': '```\nsubmit({"system_level":"Application","fault_type":"Misconfiguration"})\n```'},
                   {'role': 'env', 'content': 'Error parsing response'}]}
    assert not native_inputs(s, 'source')['accepted']


def test_cutoff_prevents_repaired_state_and_script_outputs_becoming_diagnosis():
    s = {'trace': [
        {'role': 'assistant', 'content': '```\nexec_shell("kubectl patch deployment api -p something")\n```'},
        {'role': 'env', 'content': 'deployment patched'},
        {'role': 'assistant', 'content': '```\nexec_shell("kubectl logs database")\n```'},
        {'role': 'env', 'content': 'UserNotFound Authentication failed'},
        {'role': 'assistant', 'content': '```\nsubmit({"system_level":"Application","fault_type":"Misconfiguration"})\n```'},
        {'role': 'env', 'content': '1'}]}
    r = native_inputs(s, 'source')
    assert r['accepted'] and r['observations'] == [] and r['mutation_cutoff_trace_index'] == 0


def test_compound_read_yaml_objects_are_bound_by_their_metadata():
    service = {'apiVersion': 'v1', 'kind': 'Service', 'metadata': {'name': 'api', 'namespace': 'ns'},
               'spec': {'ports': [{'port': 80, 'targetPort': 4321}]}}
    deployment = {'apiVersion': 'apps/v1', 'kind': 'Deployment', 'metadata': {'name': 'api', 'namespace': 'ns'},
                  'spec': {'template': {'spec': {'containers': [{'ports': [{'containerPort': 5678}]}]}}}}
    import yaml
    text = yaml.safe_dump(service, sort_keys=False) + '---DEPLOY---\n' + yaml.safe_dump(deployment, sort_keys=False)
    text += '[2026-Nov-11 21:23:40] application startup log\n'
    data = [obs('combined', 'kubectl get svc api -n ns -o yaml; kubectl get deploy api -n ns -o yaml', text)]
    assert adapt_labels(ORIGINAL, data)['proposal']['system_level'] == 'Virtualization'


def test_echo_cannot_fabricate_structural_evidence():
    cmd = "kubectl get pods; echo 'apiVersion: v1\nkind: Service\nmetadata:\n  name: api'"
    assert command_context(cmd) is None


def test_literal_jsonpath_delimiters_do_not_become_shell_operators():
    ctx = command_context("kubectl get deploy api -n ns -o 'jsonpath={.spec.template.spec.containers[0].ports}||{.status}'")
    assert ctx['kind'] == 'Deployment' and ctx['names'] == ['api']
    data = [obs('s', 'kubectl get svc api -n ns -o jsonpath={.spec.ports}',
                '[{"port":80,"targetPort":4321}]'),
            obs('d', "kubectl get deploy api -n ns -o 'jsonpath={.spec.template.spec.containers[0].ports}||{.status}'",
                '[{"containerPort":5678}]||{}')]
    assert adapt_labels(ORIGINAL, data)['proposal'] is not None


def test_same_name_different_selector_or_metadata_namespace_abstains():
    data = port_observations()
    s = json.loads(data[0].text); d = json.loads(data[1].text)
    s['spec']['selector'] = {'app': 'different'}
    d['spec']['template']['metadata'] = {'labels': {'app': 'api'}}
    data = [obs('s', data[0].command, s), obs('d', data[1].command, d)]
    assert adapt_labels(ORIGINAL, data)['proposal'] is None
    d['metadata']['namespace'] = 'other'
    assert adapt_labels(ORIGINAL, [port_observations()[0], obs('d', data[1].command, d)])['proposal'] is None


def test_wrong_binary_needs_independent_expected_command_and_runtime():
    current = {'kind': 'Deployment', 'metadata': {'name': 'handler'},
               'spec': {'template': {'spec': {'containers': [{'command': ['other-handler']} ]}}}}
    log = obs('l', 'kubectl logs handler -n ns', 'cmd/other-handler/main.go:31 starting')
    assert adapt_labels(ORIGINAL, [obs('d', 'kubectl get deploy handler -n ns -o json', current), log], profile='compat')['proposal'] is None
    prior = {'spec': {'template': {'spec': {'containers': [{'command': ['handler']}]}}}}
    current['metadata']['annotations'] = {'kubectl.kubernetes.io/last-applied-configuration': json.dumps(prior)}
    data = [obs('d', 'kubectl get deploy handler -n ns -o json', current), log]
    assert adapt_labels(ORIGINAL, data, profile='compat')['proposal']['fault_type'] == 'Network/Storage Issue'


def test_expected_label_strings_in_observation_metadata_have_no_effect():
    data = port_observations()
    obj = json.loads(data[0].text)
    obj['ground_truth'] = {'system_level': 'Hardware', 'fault_type': 'Code Defect'}
    changed = [obs('s', data[0].command, obj), data[1]]
    assert adapt_labels(ORIGINAL, changed)['adapted'] == adapt_labels(ORIGINAL, data)['adapted']
