from scripts.simulate_full_b0 import select_early, prefix_cost, expert_choice


def candidate(name='api', level='Application', fault='Misconfiguration'):
    return {'component': {'namespace': 'ns', 'kind': 'Service', 'name': name},
            'system_level': level, 'fault_type': fault}


def snapshot(n, *, matched=True, name='api', mechanism='port', assessed=True):
    c = candidate(name)
    labels = {'system_level': 'Virtualization', 'fault_type': 'Misconfiguration'}
    pred = {'candidate': c, 'labels': labels,
            'adapter': {'status': 'matched' if matched else 'no_supported_rule',
                        'matches': [{'mechanism': mechanism, 'component': {'namespace': 'ns', 'name': name}}]
                                    if matched else []}}
    return {'round': n, 'final': pred, 'assessed': pred if assessed else None}


def test_first_supported_rule_stops_only_at_observed_proof():
    chosen, phase = select_early([snapshot(1, matched=False), snapshot(2)], 'first_supported_rule')
    assert chosen['round'] == 2 and phase == 'final'
    assert select_early([snapshot(1, matched=False)], 'first_supported_rule') == (None, None)


def test_stable_mechanism_resets_on_component_change_or_unscored_round():
    rows = [snapshot(1), snapshot(2, name='other'), snapshot(3, name='other')]
    assert select_early(rows, 'two_supported_mechanisms')[0]['round'] == 3
    assert select_early([snapshot(1), {'round': 2, 'final': None}, snapshot(3)],
                        'two_supported_mechanisms') == (None, None)


def test_pre_calibration_stop_uses_assessed_state_not_future_calibration():
    s = snapshot(1); s['final'] = None
    assert select_early([s], 'pre_calibration_supported_rule')[1] == 'assessed'
    assert select_early([s], 'first_supported_rule') == (None, None)


def test_prefix_accounting_excludes_current_stop_and_future_rounds():
    def usage(n): return {'prompt_tokens': n, 'completion_tokens': n, 'llm_calls': 1}
    stages = {'team_selection': usage(1), 'round1_expert_x': usage(10),
              'round1_workspace_assessment': usage(20), 'round1_memory_calibration': usage(30),
              'stop_adjust_round1': usage(40), 'round2_expert_x': usage(50)}
    assert prefix_cost(stages, 1, 'assessed') == {'prompt_tokens': 31, 'completion_tokens': 31, 'llm_calls': 3}
    assert prefix_cost(stages, 1, 'final')['prompt_tokens'] == 61
    assert prefix_cost(stages, 2, 'final')['prompt_tokens'] == 151


def test_expert_vote_uses_each_expert_top_once_and_no_oracle():
    a, b = candidate('a'), candidate('b')
    outputs = {'role1': {'candidates': [{'root_cause': a, 'raw_confidence': .8},
                                      {'root_cause': b, 'raw_confidence': .7}]},
               'role2': {'candidates': [{'root_cause': b, 'raw_confidence': .6}]},
               'role3': {'candidates': [{'root_cause': b, 'raw_confidence': .5}]}}
    assert expert_choice(outputs, 'plurality')['component']['name'] == 'b'
    assert expert_choice(outputs, 'raw_sum')['component']['name'] == 'b'
