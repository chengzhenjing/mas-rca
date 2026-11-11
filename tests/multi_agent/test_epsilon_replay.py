from scripts.replay_epsilon import replay


def row(n, gain, name='svc', fault='Misconfiguration', action='adjust'):
    return {'round': n, 'delta_hat': gain, 'action': action,
            'top1': {'component': {'namespace': 'ns', 'kind': 'Deployment', 'name': name},
                     'system_level': 'Application', 'fault_type': fault, 'confidence': 0.7}}


def test_two_consecutive_low_gains_stop_at_second_round():
    r = replay([row(1, 0.03), row(2, 0.02), row(3, 0.2)], 0.05)
    assert r['round'] == 2 and not r['forced']


def test_equal_threshold_is_not_low_and_resets_streak():
    r = replay([row(1, 0.03), row(2, 0.05), row(3, 0.03)], 0.05)
    assert r['action'] == 'unobserved' and r['low_gain_streak'] == 1


def test_changed_complete_identity_resets_streak():
    r = replay([row(1, 0.03), row(2, 0.02, name='other'), row(3, 0.01, name='other')], 0.05)
    assert r['round'] == 3
    r = replay([row(1, 0.03), row(2, 0.02, fault='Code Defect')], 0.05)
    assert r['action'] == 'unobserved' and r['low_gain_streak'] == 1


def test_zero_epsilon_collects_to_limit():
    r = replay([row(n, 0.0) for n in range(1, 6)], 0)
    assert r['round'] == 5 and r['forced']


def test_failure_is_not_replayed_as_a_normal_stop():
    bad = {'round': 2, 'delta_hat': None, 'action': 'fail', 'top1': None, 'scored': False}
    r = replay([row(1, 0.01), bad], 0.05)
    assert r['action'] == 'fail' and r['submitted']['round'] == 1
