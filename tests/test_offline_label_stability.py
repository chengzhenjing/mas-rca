from scripts.simulate_label_stability import update_sequence, within_component


def root(label, name='worker'):
    return {'component': {'namespace': 'ns', 'kind': 'Deployment', 'name': name},
            'system_level': 'Application', 'fault_type': label}


def prediction(label):
    c = root(label)
    return {'candidate': c, 'labels': {k: c[k] for k in ('system_level', 'fault_type')}}


def candidate(label, confidence, name='worker'):
    return {'root_cause': root(label, name), 'raw_confidence': confidence}


def test_two_confirmations_can_lock_initial_error_and_needs_consecutive_support():
    a, b = prediction('Code Defect'), prediction('Misconfiguration')
    alternating = update_sequence([a, b, a, b], 'two_confirmations')
    assert all(x['labels'] == a['labels'] for x in alternating)
    assert update_sequence([a, b, b], 'two_confirmations')[-1]['labels'] == b['labels']


def test_temporal_majority_tie_retains_incumbent_without_truth():
    a, b = prediction('Code Defect'), prediction('Misconfiguration')
    result = update_sequence([a, b, b], 'temporal_majority')
    assert result[1]['labels'] == a['labels']
    assert result[2]['labels'] == b['labels']


def test_label_aggregation_cannot_change_component_and_does_not_mutate_original():
    original = prediction('Code Defect')
    outputs = {'a': {'candidates': [candidate('Misconfiguration', .8), candidate('Code Defect', .3)]},
               'b': {'candidates': [candidate('Misconfiguration', .7), candidate('Code Defect', .4)]},
               'c': {'candidates': [candidate('Code Defect', 1., 'another-worker')]}}
    selected = within_component(outputs, original)
    assert selected['fault_type'] == 'Misconfiguration'
    assert selected['component'] == original['candidate']['component']
    assert original['candidate']['fault_type'] == 'Code Defect'


def test_duplicate_same_expert_support_is_not_double_counted():
    outputs = {'a': {'candidates': [candidate('Misconfiguration', .7), candidate('Misconfiguration', .7)]},
               'b': {'candidates': [candidate('Code Defect', .9)]}}
    assert within_component(outputs, prediction('Code Defect'))['fault_type'] == 'Code Defect'


def test_no_support_or_tie_retains_original_candidate():
    original = prediction('Code Defect')
    assert within_component({}, original) == original['candidate']
    outputs = {'a': {'candidates': [candidate('Misconfiguration', .5), candidate('Code Defect', .5)]}}
    assert within_component(outputs, original) == original['candidate']
