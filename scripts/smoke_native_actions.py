"""Sequential four-method smoke run on one analysis case, with native actions for every method."""
import argparse
import asyncio
import contextlib
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


async def main(args):
    from dotenv import dotenv_values
    from baseline.b1_react import ReActAgent, run_problem as react_run
    from baseline.b4_flash import FlashAgent, run_problem as flash_run
    from run_diagnosis import main as multi_run
    from aiopslab.orchestrator.orchestrator import Orchestrator
    from aiopslab.service.shell import Shell

    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    output = args.output_root or ROOT / 'aiopslab/data/results/native_actions_smoke' / stamp
    output.mkdir(parents=True, exist_ok=False)
    settings = dotenv_values(ROOT / '.env')
    prefix = args.provider.upper()
    snapshot = ROOT / 'memory_snapshots/baseline_v1_frozen'
    digest = lambda: {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.glob('*') if p.is_file()}
    manifest = {'problem_id': args.problem, 'model': settings[f'{prefix}_MODEL'], 'action_backend': 'aiopslab_native',
                'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'max_rounds': args.max_rounds, 'max_steps_single_agent': args.max_steps,
                'snapshot': str(snapshot), 'snapshot_before': digest(), 'groups': {}}
    (output / 'source.patch').write_bytes(subprocess.check_output(['git', 'diff', 'HEAD'], cwd=ROOT))
    (output / 'action_backend.py').write_bytes((ROOT / 'aiopslab/orchestrator/action_backend.py').read_bytes())
    original_init = Orchestrator.init_problem

    def init_and_validate(orch, problem_id):
        result = original_init(orch, problem_id)
        if problem_id == 'misconfig_app_hotel_res-analysis-1':
            raw = Shell.exec('kubectl get deployment geo -n test-hotel-reservation -o json')
            try:
                deployment = json.loads(raw)
                images = [c['image'] for c in deployment['spec']['template']['spec']['containers']]
                validation = {'valid': 'yinfangchen/geo:app3' in images, 'images': images}
            except Exception as exc:
                validation = {'valid': False, 'error': str(exc)}
            Path(orch.results_dir, 'independent_fault_validation.json').write_text(json.dumps(validation, indent=2))
        return result

    Orchestrator.init_problem = init_and_validate
    print(f'OUTPUT {output}', flush=True)
    for group in ['Full', 'B0', 'B1', 'B4']:
        manifest['groups'][group] = {'status': 'running'}
        (output / 'run_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        print(f'START {group}', flush=True)
        try:
            with (output / f'{group}.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                if group in {'Full', 'B0'}:
                    await multi_run(args.provider, [args.problem], args.max_rounds, None,
                                    team_mode='dynamic' if group == 'Full' else 'static', calibrate=group == 'Full',
                                    stop_rule='delta' if group == 'Full' else 'threshold', use_memory=group == 'Full',
                                    share_evidence=True, classification='system_layer', output_root=output,
                                    condition=group, memory_snapshot=str(snapshot) if group == 'Full' else None)
                    summary = json.loads((output / group / 'batch_summary.json').read_text())
                    manifest['groups'][group] = {'status': 'finished', 'summary': summary}
                else:
                    agent_type, run = (ReActAgent, react_run) if group == 'B1' else (FlashAgent, flash_run)
                    agent = agent_type(model=settings[f'{prefix}_MODEL'], api_key=settings[f'{prefix}_API_KEY'],
                                       base_url=settings[f'{prefix}_BASE_URL'])
                    meta = await run(args.problem, agent=agent, max_steps=args.max_steps, output_root=output / group)
                    manifest['groups'][group] = {'status': 'finished', 'metadata': meta}
                    agent.client.close()
        except Exception as exc:
            manifest['groups'][group] = {'status': 'error', 'error': f'{type(exc).__name__}: {exc}'}
        (output / 'run_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        print(f'END {group} {manifest["groups"][group]["status"]}', flush=True)
    manifest['snapshot_after'] = digest()
    manifest['snapshot_unchanged'] = manifest['snapshot_before'] == manifest['snapshot_after']
    (output / 'run_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    Orchestrator.init_problem = original_init
    print(f'FINISHED {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--problem', default='misconfig_app_hotel_res-analysis-1')
    parser.add_argument('--provider', default='qwen', choices=['qwen', 'deepseek'])
    parser.add_argument('--max-rounds', type=int, default=5)
    parser.add_argument('--max-steps', type=int, default=20)
    parser.add_argument('--output-root', type=Path)
    asyncio.run(main(parser.parse_args()))
