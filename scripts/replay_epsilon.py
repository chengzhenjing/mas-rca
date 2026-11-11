"""Replay delta stopping thresholds over saved full-budget diagnosis trajectories.

No model or cluster calls. Counterfactuals reuse the observed prefix because
recruitment and estimation do not depend on epsilon before the stop decision.
The resulting threshold choice is exploratory calibration on these cases only.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aiopslab.multi_agent.stop_adjust import _candidate_identity

COMMON_EPSILONS = [0.0, 0.01, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3, 0.4, 0.5]


def replay(rounds, epsilon, max_rounds=5):
    """Match the live strict '< epsilon' rule, full identity, streak resets and failures."""
    previous, last_scored, streak = None, None, 0
    for row in rounds:
        top = row.get('top1')
        if top and row.get('scored', True):
            last_scored = row
        if row.get('action') == 'fail':
            return {'action': 'fail', 'round': row['round'], 'submitted': last_scored,
                    'forced': False, 'low_gain_streak': streak}
        gain = row.get('delta_hat')
        if gain is None:
            return {'action': 'unobserved', 'round': row['round'], 'submitted': last_scored,
                    'forced': False, 'low_gain_streak': streak}
        same = (top is not None and previous is not None
                and _candidate_identity(top) == _candidate_identity(previous))
        streak = (streak + 1 if same else 1) if gain < epsilon else 0
        forced = row['round'] >= max_rounds
        if streak >= 2 or forced:
            return {'action': 'stop', 'round': row['round'], 'submitted': last_scored,
                    'forced': forced, 'low_gain_streak': streak}
        previous = top
    return {'action': 'unobserved', 'round': rounds[-1]['round'] if rounds else None,
            'submitted': last_scored, 'forced': False, 'low_gain_streak': streak}


def load_case(folder):
    sessions = [p for p in folder.glob('*.json')
                if re.fullmatch(r'[0-9a-f-]{36}_[0-9.]+\.json', p.name)]
    if not sessions:
        raise ValueError(f'No completed native session: {folder}')
    session = json.loads(sessions[0].read_text())
    config = json.loads((folder / 'model_config.json').read_text())
    if config.get('delta_policy', {}).get('epsilon') != 0:
        raise ValueError('Collect with epsilon=0 before replaying thresholds')
    rows = []
    for path in sorted(folder.glob('stop_adjust_round[0-9].json')):
        n = int(re.search(r'round(\d+)', path.name).group(1))
        decision = json.loads(path.read_text())
        ws = json.loads((folder / f'round{n}_workspace_final.json').read_text())
        candidates = sorted(ws.get('candidates', {}).values(), key=lambda c: (-(c.get('confidence') or 0), c['id']))
        scored = bool(candidates) and not ws.get('assessment_error') and all(c.get('confidence') is not None for c in candidates)
        rows.append({'round': n, 'top1': candidates[0] if candidates else None,
                     'scored': scored, 'delta_hat': decision.get('delta_hat'), 'action': decision['action']})
    return {'case': folder.parent.name, 'rounds': rows,
            'truth': session['results']['ground_truth'], 'session_start': session['start_time'],
            'native_tta': session['results']['TTA'], 'max_rounds': config['max_rounds']}


def case_spans(spans, case):
    by_id = {s['id']: s for s in spans}
    incident = next(s for s in spans if s['name'] == 'incident_total' and s.get('problem_id') == case)
    def belongs(s):
        while s.get('parent_id') in by_id:
            if s['parent_id'] == incident['id']:
                return True
            s = by_id[s['parent_id']]
        return False
    return [s for s in spans if belongs(s)]


def evaluate(case, epsilon, spans):
    result = replay(case['rounds'], epsilon, case['max_rounds'])
    chosen = result.pop('submitted')
    top = chosen.get('top1') if chosen else None
    truth = case['truth']
    correct = bool(top) and all(top[k].casefold() == truth[k].casefold() for k in ('system_level', 'fault_type'))
    scoped = case_spans(spans, case['case'])
    stop = next((s for s in scoped if s['name'] == 'stop_adjust_total'
                 and s['stage'] == f"stop_adjust_round{result['round']}"), None)
    seconds = None
    if stop and result['action'] != 'unobserved':
        # In the collected path recruitment follows the decision. An earlier STOP
        # would skip its model call; subtract that nested duration from the prefix.
        recruit = sum(s['seconds'] for s in scoped if s['name'] == 'team_recruitment'
                      and s['parent_id'] == stop['id']) if not result['forced'] else 0
        end = datetime.fromisoformat(stop['started_at']).timestamp() + stop['seconds'] - recruit
        seconds = max(0.0, end - case['session_start'])
    return {'case': case['case'], 'epsilon': epsilon, **result, 'success': correct,
            'usable_success': correct and result['action'] == 'stop',
            'submitted_round': chosen['round'] if chosen else None,
            'top1': None if top is None else {k: top[k] for k in ('component', 'system_level', 'fault_type', 'confidence')},
            'estimated_tta_seconds': seconds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    root = args.root
    cases = [load_case(p) for p in sorted((root / 'Full').glob('*/repeat1'))]
    timings = json.loads((root / 'timings_summary.json').read_text())
    spans = timings['spans']
    boundaries = {r['delta_hat'] for c in cases for r in c['rounds'] if r.get('delta_hat') is not None}
    epsilons = sorted(set(COMMON_EPSILONS) | {round(x + 0.000001, 6) for x in boundaries if x < 1})
    results = [evaluate(c, e, spans) for e in epsilons for c in cases]
    summary = []
    for e in epsilons:
        rows = [r for r in results if r['epsilon'] == e]
        observed = all(r['estimated_tta_seconds'] is not None for r in rows)
        summary.append({'epsilon': e, 'usable_successes': sum(r['usable_success'] for r in rows),
                        'native_label_successes': sum(r['success'] for r in rows), 'cases': len(rows),
                        'mean_rounds': sum(r['round'] or 0 for r in rows) / len(rows),
                        'mean_estimated_tta_seconds': (sum(r['estimated_tta_seconds'] for r in rows) / len(rows)
                                                       if observed else None),
                        'forced_stops': sum(r['forced'] for r in rows),
                        'stops': {r['case']: {'round': r['round'], 'action': r['action'], 'success': r['success']}
                                  for r in rows}})
    common = [r for r in summary if r['epsilon'] in COMMON_EPSILONS and r['mean_estimated_tta_seconds'] is not None]
    best = min(common, key=lambda r: (-r['usable_successes'], r['mean_estimated_tta_seconds'], r['epsilon'])) if common else None
    data = {'scope': 'Exploratory calibration on these saved trajectories; not held-out validation',
            'rule': 'Two consecutive gains strictly below epsilon and identical component+layer+fault top-1',
            'tta_note': 'Counterfactual elapsed-time estimate, subtracting skipped stop-round recruitment',
            'cases': cases, 'results': results, 'summary': summary, 'best_observed_common_grid': best}
    (root / 'epsilon_replay.json').write_text(json.dumps(data, ensure_ascii=False, indent=2))
    lines = ['# ε sensitivity replay', '', data['scope'], '', data['rule'], '', data['tta_note'], '',
             '| ε | Usable correct | Mean rounds | Estimated mean TTA / s | Forced stops | Case stops |',
             '|---:|---:|---:|---:|---:|---|']
    for r in summary:
        sec = r['mean_estimated_tta_seconds']
        desc = '; '.join(f"{c}: r{s['round']} {s['action']} {'correct' if s['success'] else 'wrong'}"
                         for c, s in r['stops'].items())
        lines.append(f"| {r['epsilon']:.6g} | {r['usable_successes']}/{len(cases)} | {r['mean_rounds']:.1f} | "
                     f"{f'{sec:.1f}' if sec is not None else 'unobserved'} | {r['forced_stops']} | {desc} |")
    lines += ['', 'Timing values are replay estimates, not repeated live runs. Candidate identity changes reset the streak.']
    (root / 'epsilon_replay.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'best_observed_common_grid': best, 'summary': summary}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
