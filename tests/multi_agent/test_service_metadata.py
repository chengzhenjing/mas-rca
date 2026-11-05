import copy

from aiopslab.multi_agent.service_metadata import collect_service_metadata


def deployment(replicas=1, image='service:v1'):
    return {'metadata': {'name': 'user-service', 'namespace': 'app', 'uid': 'd1'},
            'spec': {'replicas': replicas, 'selector': {'matchLabels': {'service': 'user-service'}},
                     'template': {'metadata': {'labels': {'service': 'user-service'}},
                                  'spec': {'containers': [{'name': 'user', 'image': image}]}}}}


def service(port=9090):
    return {'metadata': {'name': 'user-service', 'namespace': 'app'},
            'spec': {'selector': {'service': 'user-service'}, 'type': 'ClusterIP', 'clusterIP': '10.1.0.1',
                     'ports': [{'port': 9090, 'targetPort': port}]}}


def test_first_snapshot_has_automatic_configuration_version_and_unknown_changes():
    d = deployment(); original = copy.deepcopy(d)
    result = collect_service_metadata([d], [], [service()])['user-service']
    assert result['version'].startswith('k8s-config:')
    assert result['version_source'] == 'kubernetes_configuration'
    assert result['declared_version'] is None
    assert result['change_set'] is None and result['baseline_round_id'] is None
    assert result['resolved_image_ids'] == {} and result['images'] == {'user': 'service:v1'}
    assert d == original


def test_scale_changes_are_separate_from_release_configuration_version():
    before = collect_service_metadata([deployment()], [], [service()])
    after = collect_service_metadata([deployment(0)], [], [service()], previous=before, baseline_round_id='r1')
    assert after['user-service']['version'] == before['user-service']['version']
    assert after['user-service']['change_set'] == [{'field': '/deployment_spec/replicas', 'before': 1, 'after': 0}]
    assert after['user-service']['baseline_round_id'] == 'r1'


def test_image_and_service_configuration_changes_produce_new_versions():
    before = collect_service_metadata([deployment()], [], [service()])
    after = collect_service_metadata([deployment(image='service:v2')], [], [service(8080)], previous=before)
    assert before['user-service']['version'] != after['user-service']['version']
    assert {c['field'] for c in after['user-service']['change_set']} == {
        '/deployment_spec/template/spec/containers', '/service_specs/user-service/ports'}


def test_redeploy_uid_timestamps_status_and_generated_service_addresses_do_not_create_changes():
    before = collect_service_metadata([deployment()], [], [service()])
    d, s = deployment(), service()
    d['metadata'].update(uid='d2', creationTimestamp='later')
    d['spec']['template']['metadata']['creationTimestamp'] = None
    d['status'] = {'availableReplicas': 0}
    s['spec']['clusterIP'] = '10.1.0.2'
    after = collect_service_metadata([d], [], [s], previous=before)
    assert after['user-service']['version'] == before['user-service']['version']
    assert after['user-service']['change_set'] == []


def test_resolved_images_come_only_from_matching_namespace_and_pods():
    pod = {'metadata': {'namespace': 'app', 'labels': {'service': 'user-service'}},
           'status': {'containerStatuses': [{'name': 'user', 'imageID': 'repo@sha256:actual'}]}}
    wrong = copy.deepcopy(pod); wrong['metadata']['namespace'] = 'other'
    wrong['status']['containerStatuses'][0]['imageID'] = 'repo@sha256:other'
    result = collect_service_metadata([deployment()], [pod, wrong])['user-service']
    assert result['resolved_image_ids'] == {'user': ['repo@sha256:actual']}
    # Replica-zero snapshots do not invent the deleted Pod's artifact digest.
    assert collect_service_metadata([deployment(0)], [])['user-service']['resolved_image_ids'] == {}


def test_unknown_old_metadata_does_not_become_a_baseline():
    result = collect_service_metadata([deployment()], [], previous={
        'user-service': {'version': None, 'change_set': None}}, baseline_round_id='r1')['user-service']
    assert result['change_set'] is None and result['baseline_round_id'] is None


def test_mutable_image_digest_changes_are_observed_but_missing_pods_are_not_image_changes():
    pod = {'metadata': {'namespace': 'app', 'labels': {'service': 'user-service'}},
           'status': {'containerStatuses': [{'name': 'user', 'imageID': 'repo@sha256:first'}]}}
    before = collect_service_metadata([deployment()], [pod])
    pod['status']['containerStatuses'][0]['imageID'] = 'repo@sha256:second'
    after = collect_service_metadata([deployment()], [pod], previous=before)['user-service']
    assert after['change_set'] == [{'field': '/resolved_image_ids/user',
                                   'before': ['repo@sha256:first'], 'after': ['repo@sha256:second']}]
    absent = collect_service_metadata([deployment()], [], previous=before)['user-service']
    assert absent['change_set'] == [] and absent['resolved_image_ids'] == {}


def test_service_additions_and_removals_are_reported_against_a_known_baseline():
    added = collect_service_metadata([deployment()], [], previous={}, baseline_round_id='r1')
    assert added['user-service']['change_set'][0]['before'] is None
    assert added['user-service']['baseline_round_id'] == 'r1'
    removed = collect_service_metadata([], [], previous=added, baseline_round_id='r2')['user-service']
    assert removed['present'] is False and removed['version'] is None
    assert removed['change_set'][0]['after'] is None and removed['baseline_round_id'] == 'r2'


def test_snapshot_keeps_only_diagnosis_relevant_configuration():
    d = deployment()
    d['spec']['strategy'] = {'type': 'RollingUpdate'}
    d['spec']['template']['spec']['dnsConfig'] = {'options': [{'name': 'ndots'}]}
    d['spec']['template']['spec']['containers'][0]['livenessProbe'] = {'httpGet': {'path': '/', 'port': 9090}}
    before = collect_service_metadata([d], [], [service()])
    assert before['user-service']['snapshot'] == {
        'deployment_spec': {'replicas': 1, 'selector': {'matchLabels': {'service': 'user-service'}},
                            'template': {'metadata': {'labels': {'service': 'user-service'}},
                                         'spec': {'containers': [{'name': 'user', 'image': 'service:v1'}]}}},
        'service_specs': {'user-service': {'selector': {'service': 'user-service'}, 'type': 'ClusterIP',
                                           'ports': [{'port': 9090, 'targetPort': 9090}]}}}
    d['spec']['strategy']['type'] = 'Recreate'
    d['spec']['template']['spec']['dnsConfig']['options'][0]['name'] = 'ndots2'
    d['spec']['template']['spec']['containers'][0]['livenessProbe']['httpGet']['path'] = '/health'
    after = collect_service_metadata([d], [], [service()], previous=before)['user-service']
    assert after['version'] == before['user-service']['version'] and after['change_set'] == []


def test_large_change_values_are_truncated_but_field_paths_are_kept():
    added = collect_service_metadata([deployment()], [], previous={}, baseline_round_id='r1')['user-service']
    change = added['change_set'][0]
    assert change['field'] == '/' and change['before'] is None
    assert isinstance(change['after'], str) and len(change['after']) <= 121 and change['after'].endswith('…')
    removed = collect_service_metadata([], [], previous={'user-service': added}, baseline_round_id='r2')['user-service']
    assert removed['change_set'][0]['field'] == '/'
    assert isinstance(removed['change_set'][0]['before'], str)
    assert removed['change_set'][0]['before'].endswith('…')
