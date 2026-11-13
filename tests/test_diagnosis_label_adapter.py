import json

from aiopslab.diagnosis_label_adapter import (Observation, adapt_labels, command_context,
                                             observations_from_tool_results, load_policy)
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


def test_user_not_found_does_not_force_a_benchmark_storage_label():
    data = [obs('log', 'kubectl logs database-1234567890-abcde -n ns',
                'UserNotFound: Could not find user operator; Authentication failed')]
    assert not adapt_labels(ORIGINAL, data)['changed']
    r = adapt_labels(ORIGINAL, data, profile='compat')
    assert r['adapted'] == ORIGINAL and r['proposal'] is None


def test_multiple_incompatible_mechanisms_abstain_without_score_oracle():
    data = port_observations() + [
        obs('d2', 'kubectl get deploy worker -n ns -o json', {
            'kind': 'Deployment', 'metadata': {'name': 'worker'}, 'spec': {'replicas': 0}}),
        obs('e', 'kubectl get events -n ns', 'Scaled down replica set worker-1234567890 from 3 to 0')]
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
    assert adapt_labels(ORIGINAL, data, profile='compat')['proposal'] is None


def test_expected_label_strings_in_observation_metadata_have_no_effect():
    data = port_observations()
    obj = json.loads(data[0].text)
    obj['ground_truth'] = {'system_level': 'Hardware', 'fault_type': 'Code Defect'}
    changed = [obs('s', data[0].command, obj), data[1]]
    assert adapt_labels(ORIGINAL, changed)['adapted'] == adapt_labels(ORIGINAL, data)['adapted']


def test_native_exec_shell_records_and_legacy_kubectl_records_are_equivalent():
    direct = port_observations()
    records = {'role': {o.id: {'source': {'tool': 'exec_shell', 'args': [o.command],
                         'parameters': {'command': o.command}}, 'output': o.text, 'ok': True}
                        for o in direct}}
    decoded = observations_from_tool_results(records)
    assert [o.command for o in decoded] == [o.command for o in direct]
    assert adapt_labels(ORIGINAL, decoded)['adapted'] == adapt_labels(ORIGINAL, direct)['adapted']
    assert adapt_labels(ORIGINAL, decoded)['changed']


def test_native_log_api_and_unknown_tools_are_not_misread_as_kubectl_args():
    records = {'db': {
        'db:q1': {'source': {'tool': 'get_logs', 'args': ['ns', 'database'],
                            'parameters': {'namespace': 'ns', 'service': 'database'}},
                  'output': 'UserNotFound Authentication failed', 'ok': True},
        'db:q2': {'source': {'tool': 'get_metrics', 'args': ['ns', 'database']},
                  'output': 'UserNotFound Authentication failed', 'ok': True}}}
    decoded = observations_from_tool_results(records)
    assert len(decoded) == 1 and decoded[0].command == 'kubectl logs deployment/database -n ns'
    result = adapt_labels(ORIGINAL, decoded, profile='compat')
    assert result['proposal'] is None and result['adapted'] == ORIGINAL
    assert {'user_missing', 'authentication_failure'} <= {f['property'] for f in result['facts']}


def test_active_v2_policy_has_exactly_three_generic_rules_and_compat_is_an_alias():
    policy = load_policy()
    assert policy['version'] == 'evidence-label-adapter-v2-core-only'
    assert {r['mechanism'] for r in policy['rules']} == {
        'service_target_port_mismatch', 'deployment_scaled_to_zero', 'required_node_absent'}
    a = adapt_labels(ORIGINAL, port_observations(), profile='core')
    b = adapt_labels(ORIGINAL, port_observations(), profile='compat')
    assert a['adapted'] == b['adapted'] and a['matches'] == b['matches']


def test_application_database_port_evidence_no_longer_forces_misconfiguration():
    original = {'system_level': 'Application', 'fault_type': 'Code Defect'}
    data = [obs('log', 'kubectl logs app -n ns', 'Read database URL: backend:12345\npanic: no reachable servers'),
            obs('svc', 'kubectl get svc backend -n ns -o json', {
                'kind': 'Service', 'metadata': {'name': 'backend'}, 'spec': {'ports': [{'port': 23456}]}})]
    for profile in ['core', 'compat']:
        result = adapt_labels(original, data, profile=profile)
        assert result['adapted'] == original and not result['changed'] and result['proposal'] is None


def test_native_shell_arguments_fallback_keeps_command_intact():
    records = {'role': {'q1': {'source': {'tool': 'exec_shell', 'args': ['kubectl get nodes -o wide']},
                                'ok': True, 'output': 'NAME STATUS\nworker Ready'}}}
    assert observations_from_tool_results(records)[0].command == 'kubectl get nodes -o wide'


def test_read_only_head_and_sed_preserve_structural_evidence_but_substitution_is_rejected():
    data = port_observations()
    data[0] = obs('s', data[0].command + ' | head -60', data[0].text)
    data[1] = obs('d', data[1].command + " | sed -n '1,100p'", data[1].text)
    assert adapt_labels(ORIGINAL, data)['proposal']['system_level'] == 'Virtualization'
    assert command_context("kubectl get svc api -o yaml | sed 's/5678/4321/g'") is None
    assert command_context('kubectl get svc api -o yaml | python -c something') is None


def test_compound_typed_json_fields_keep_resource_and_namespace_binding():
    command = ("kubectl get svc api -n ns -o jsonpath='{.spec.ports}'; echo; echo ---; "
               "kubectl get deploy api -n ns -o jsonpath='{.spec.template.spec.containers[0].ports}'; echo")
    text = '[{"port":80,"targetPort":4321}]\n\n---\n[{"containerPort":5678}]\n'
    r = adapt_labels(ORIGINAL, [obs('q', command, text)])
    assert r['proposal']['system_level'] == 'Virtualization'
    assert all(f['entity'] == 'api' and f['namespace'] == 'ns' for f in r['facts'])
    assert adapt_labels(ORIGINAL, [obs('q', command.replace('deploy api -n ns', 'deploy api -n other'), text)])['proposal'] is None


def test_name_prefixed_jsonpath_ranges_do_not_mix_other_workload_ports():
    command = ("kubectl get svc api other -n ns -o 'jsonpath={range .items[*]}{.metadata.name} ports={.spec.ports}{end}'; echo ---; "
               "kubectl get deploy api other -n ns -o 'jsonpath={range .items[*]}{.metadata.name} containers={.spec.template.spec.containers[0].ports}{end}'")
    text = ('api ports=[{"port":80,"targetPort":4321}]\nother ports=[{"port":80,"targetPort":5678}]\n---\n'
            'api containers=[{"containerPort":5678}]\nother containers=[{"containerPort":5678}]\n')
    r = adapt_labels(ORIGINAL, [obs('q', command, text)])
    assert [p['component']['name'] for p in r['matches']] == ['api']


def test_ambiguous_anonymous_fields_and_configmap_scripts_abstain():
    command = ("kubectl get svc api other -n ns -o jsonpath='{.spec.ports}'; "
               "kubectl get deploy api other -n ns -o jsonpath='{.spec.template.spec.containers[0].ports}'")
    text = '[{"port":80,"targetPort":4321}]\n[{"containerPort":5678}]'
    assert adapt_labels(ORIGINAL, [obs('q', command, text)])['proposal'] is None
    assert adapt_labels(ORIGINAL, [obs('q', command + '; kubectl get cm fixture -n ns', text)])['proposal'] is None


def test_null_optional_kubernetes_fields_do_not_abort_replay():
    data = port_observations()
    obj = json.loads(data[1].text)
    obj['metadata']['annotations'] = None
    obj['spec']['template']['metadata'] = None
    obj['spec']['template']['spec']['containers'].append({'name': 'sidecar', 'ports': None})
    assert adapt_labels(ORIGINAL, [data[0], obs('d', data[1].command, obj)])['proposal'] is not None
    for field in ['spec', 'metadata']:
        malformed = {'kind': 'Deployment', field: None}
        assert adapt_labels(ORIGINAL, [data[0], obs('d', data[1].command, malformed)])['proposal'] is None
