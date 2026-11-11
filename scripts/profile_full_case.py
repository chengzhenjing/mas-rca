"""Run one Full case with timing spans; instrumentation does not alter diagnosis policy.

The timing tree includes overlapping parallel experts and nested LLM/tool spans.
Use parent spans for wall time; do not sum inclusive child durations as elapsed time.
"""
import argparse
import asyncio
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
import inspect
import json
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Timings:
    def __init__(self, folder):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.origin = time.perf_counter()
        self.parent = ContextVar('timing_parent', default=None)
        self.actor = ContextVar('timing_actor', default=None)
        self.completed = []
        self.next_id = 0

    def write(self, item):
        with (self.folder / 'timings.jsonl').open('a') as stream:
            stream.write(json.dumps(item, ensure_ascii=False, default=str) + '\n')

    @contextmanager
    def span(self, name, **detail):
        from aiopslab.multi_agent.trace import current_stage
        self.next_id += 1
        start = time.perf_counter()
        item = {'id': self.next_id, 'parent_id': self.parent.get(), 'name': name,
                'stage': current_stage.get(), 'actor': self.actor.get(),
                'started_at': datetime.now(timezone.utc).isoformat(),
                'start_offset_s': start - self.origin, **detail}
        self.write({**item, 'event': 'start'})
        token = self.parent.set(item['id'])
        try:
            yield item
        except BaseException as exc:
            item['error_type'] = type(exc).__name__
            raise
        finally:
            item['seconds'] = time.perf_counter() - start
            item['end_offset_s'] = time.perf_counter() - self.origin
            self.write({**item, 'event': 'end'})
            self.completed.append(item)
            self.parent.reset(token)

    def patch(self, target, attribute, name):
        original = getattr(target, attribute)
        if inspect.iscoroutinefunction(original):
            @wraps(original)
            async def timed(*args, **kwargs):
                actor = args[0].role.id if name == 'expert_total' else self.actor.get()
                token = self.actor.set(actor)
                detail = {}
                if name == 'incident_total':
                    detail['problem_id'] = args[0] if args else kwargs['problem_id']
                if name == 'round_total':
                    detail['stage'] = f"round{args[0] if args else kwargs['n']}"
                if name == 'kubectl_read':
                    detail['args'] = args[0] if args else kwargs.get('args')
                if name == 'llm_stage':
                    detail['call_name'] = args[1] if len(args) > 1 else kwargs.get('name')
                try:
                    with self.span(name, **detail):
                        return await original(*args, **kwargs)
                finally:
                    self.actor.reset(token)
        else:
            @wraps(original)
            def timed(*args, **kwargs):
                with self.span(name):
                    return original(*args, **kwargs)
        setattr(target, attribute, timed)

    def finish(self):
        # run_round changes current_stage internally; label its enclosing span by its children.
        for row in self.completed:
            if row['name'] == 'round_total':
                child = next((r for r in self.completed if r['parent_id'] == row['id']
                              and r['name'] == 'experts_parallel'), None)
                if child:
                    row['stage'] = child['stage']
        groups = defaultdict(list)
        for row in self.completed:
            key = (row['name'], row['stage'], row.get('actor'))
            groups[key].append(row['seconds'])
        aggregates = [{'name': k[0], 'stage': k[1], 'actor': k[2], 'count': len(v),
                       'sum_seconds': sum(v), 'max_seconds': max(v)} for k, v in groups.items()]
        data = {'elapsed_seconds': time.perf_counter() - self.origin,
                'note': 'Inclusive spans overlap. Parent spans measure elapsed wall time; child sums do not.',
                'aggregates': aggregates, 'spans': self.completed}
        (self.folder / 'timings_summary.json').write_text(json.dumps(data, ensure_ascii=False, indent=2))
        lines = ['# Full case timings', '', data['note'], '',
                 f"Total elapsed: {data['elapsed_seconds']:.2f} s", '',
                 '| Stage | Span | Expert | Count | Sum s | Max s |',
                 '|---|---|---|---:|---:|---:|']
        for r in aggregates:
            lines.append(f"| {r['stage']} | {r['name']} | {r['actor'] or ''} | {r['count']} | "
                         f"{r['sum_seconds']:.2f} | {r['max_seconds']:.2f} |")
        (self.folder / 'timings.md').write_text('\n'.join(lines) + '\n')


def install(timing):
    import run_diagnosis as runner
    from aiopslab.multi_agent import diagnosis, stop_adjust
    from aiopslab.service.apps.hotelres import HotelReservation
    from aiopslab.service.apps.socialnet import SocialNetwork
    from aiopslab.service.telemetry.prometheus import Prometheus
    from aiopslab.orchestrator.problems.misconfig_app.misconfig_app_hotel_res import MisconfigAppHotelResBaseTask
    from aiopslab.orchestrator.problems.auth_miss_mongodb.auth_miss_mongodb import MongoDBAuthMissingBaseTask
    from aiopslab.orchestrator.problems.revoke_auth.revoke_auth import MongoDBRevokeAuthBaseTask
    for attr, name in [
        ('run_problem', 'incident_total'), ('run_round', 'round_total'),
        ('collect_services', 'service_metadata'), ('select_initial_team', 'team_selection'),
        ('diagnose_team', 'experts_parallel'), ('assess_workspace', 'workspace_assessment'),
        ('calibrate_workspace', 'memory_calibration'), ('assess_stop_adjust', 'stop_adjust_total'),
    ]:
        timing.patch(runner, attr, name)
    timing.patch(runner.Orchestrator, 'init_problem', 'deployment_total')
    for app in (HotelReservation, SocialNetwork):
        for attr in ['delete', 'deploy', 'cleanup']:
            timing.patch(app, attr, 'application_' + attr)
    for attr in ['deploy', 'teardown']:
        timing.patch(Prometheus, attr, 'prometheus_' + attr)
    for problem in (MisconfigAppHotelResBaseTask, MongoDBAuthMissingBaseTask, MongoDBRevokeAuthBaseTask):
        for attr in ['inject_fault', 'recover_fault', 'start_workload']:
            timing.patch(problem, attr, attr)
    timing.patch(diagnosis.ExpertAgent, 'diagnose', 'expert_total')
    timing.patch(diagnosis, '_read_kubectl', 'kubectl_read')
    timing.patch(diagnosis, 'check_gap', 'gap_access_probe')
    timing.patch(stop_adjust, '_estimate_gap_stats', 'gap_gain_estimation')
    timing.patch(stop_adjust, '_recruit_by_llm', 'team_recruitment')
    timing.patch(runner.SharedMemory, 'query', 'memory_retrieval')
    timing.patch(runner.SharedMemory, 'record_round', 'memory_write')

    factory = runner.make_llm_call
    def make_call(*args, **kwargs):
        from types import SimpleNamespace
        holder = SimpleNamespace(call=factory(*args, **kwargs))
        timing.patch(holder, 'call', 'llm_stage')
        return holder.call
    runner.make_llm_call = make_call
    return runner


def main():
    from aiopslab.multi_agent.stop_adjust import EPSILON

    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument('--problem', help='one analysis case')
    target.add_argument('--problems', help='comma-separated cases, run sequentially')
    parser.add_argument('--epsilon', type=float, default=EPSILON)
    parser.add_argument('--collect-all-rounds', action='store_true',
                        help='use epsilon=0 to collect a full trajectory for stopping-rule replay')
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--memory-snapshot', type=Path, default=ROOT / 'memory_snapshots/baseline_v1_frozen')
    args = parser.parse_args()
    problems = (args.problems.split(',') if args.problems else
                [args.problem or 'misconfig_app_hotel_res-analysis-1'])
    epsilon = 0.0 if args.collect_all_rounds else args.epsilon
    if not 0 <= epsilon <= 1:
        parser.error('--epsilon must be between 0 and 1')
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    folder = (args.output_root or ROOT / 'aiopslab/data/results/profiled_full' / stamp).resolve()
    if folder.exists() and any(folder.iterdir()):
        parser.error('Use a new output directory to avoid mixing timings or overwriting results')
    timing = Timings(folder)
    (folder / 'run_manifest.json').write_text(json.dumps({
        'problems': problems, 'condition': 'Full', 'provider': 'qwen', 'max_rounds': 5,
        'epsilon': epsilon, 'collect_all_rounds': args.collect_all_rounds,
        'memory_snapshot': str(args.memory_snapshot.resolve()),
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'argv': sys.argv, 'timing_note': 'Instrumentation only; epsilon=0 disables early stopping when collecting trajectories',
    }, ensure_ascii=False, indent=2))
    print(f'PROFILE_OUTPUT={folder}', flush=True)
    runner = install(timing)
    try:
        with timing.span('experiment_total'):
            asyncio.run(runner.main(
                'qwen', problems, 5, None, team_mode='dynamic', calibrate=True,
                stop_rule='delta', use_memory=True, share_evidence=True,
                classification='system_layer', output_root=folder, condition='Full', repeats=1,
                memory_snapshot=str(args.memory_snapshot.resolve()), epsilon=epsilon))
    finally:
        timing.finish()
        print(f'TIMING_REPORT={folder / "timings.md"}', flush=True)
    summary = json.loads((folder / 'Full/batch_summary.json').read_text())
    if summary.get('errors'):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
