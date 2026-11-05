"""Multi-round RCA diagnosis runner: batch execution of AIOpsLab analysis problems.

Usage:
  python run_diagnosis.py --problem scale_pod_zero_social_net-analysis-1 --max-rounds 3
  python run_diagnosis.py --problems all --max-rounds 5
  python run_diagnosis.py --problems k8s_target_port-misconfig-analysis-1,auth_miss_mongodb-analysis-1

Outputs <results_dir>/diagnosis_runs/<timestamp>/<problem_id>/:
  - run_summary.json (AIOpsLab native + extras)
  - result.md (human-readable)
  - trace/ (full LLM logs)
  - round*_*.json (per-stage artifacts)

Batch mode additionally writes batch_summary.json and batch_summary.md at the batch root.
"""

import argparse
import asyncio
import atexit
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import dotenv_values
from openai import AsyncOpenAI

from aiopslab.multi_agent.diagnosis import ExpertAgent, diagnose_team, SYSTEM_LEVELS, FAULT_TYPES
from aiopslab.multi_agent.experts import TeamConfig, load_expert_pool
from aiopslab.multi_agent.stop_adjust import StopAdjustInput, assess_stop_adjust
from aiopslab.multi_agent.team_selection import select_initial_team
from aiopslab.multi_agent.evidence_workspace import build_workspace, assess_workspace
from aiopslab.multi_agent.shared_memory import SharedMemory, calibrate_workspace, external_confirmation
from aiopslab.multi_agent.service_metadata import collect_service_metadata
from aiopslab.multi_agent.trace import Trace, current_stage, candidates_table, gaps_list, expert_output_summary, tool_results_summary
from aiopslab.multi_agent import run_result
from aiopslab.orchestrator import Orchestrator
from aiopslab.orchestrator.orchestrator import exit_cleanup_fault
from aiopslab.orchestrator.problems.registry import ProblemRegistry
from aiopslab.paths import BASE_PARENT_DIR, RESULTS_DIR


# Ground truth loaded from the static table extracted by scripts/extract_analysis_ground_truth.py
GT = json.loads((Path(__file__).parent / 'aiopslab/multi_agent/analysis_ground_truth.json').read_text())


@dataclass
class RoundResult:
    round_num: int
    team: TeamConfig
    workspace: dict
    errors: dict = field(default_factory=dict)
    queries: int = 0
    seconds: float = 0.0

    @property
    def ranked(self):
        return sorted(self.workspace.get('candidates', {}).values(),
                      key=lambda c: (-(c.get('confidence') or 0), c['id']))

    @property
    def top1(self):
        ranked = self.ranked
        return ranked[0] if ranked else None

    @property
    def scored(self):
        candidates = self.workspace.get('candidates', {})
        return (bool(candidates) and not self.workspace.get('assessment_error')
                and all(c.get('confidence') is not None for c in candidates.values()))


def collect_services(orch, namespace, memory, context, before):
    baseline = memory.latest_services(
        context={'application': context['application'], 'namespace': namespace}, before=before)
    serialize = orch.kubectl.apps_v1_api.api_client.sanitize_for_serialization
    return collect_service_metadata(
        serialize(orch.kubectl.apps_v1_api.list_namespaced_deployment(namespace).items),
        serialize(orch.kubectl.core_v1_api.list_namespaced_pod(namespace).items),
        serialize(orch.kubectl.core_v1_api.list_namespaced_service(namespace).items),
        baseline=baseline,
    )


async def llm_call(client, model, folder: Path, name: str, messages: list):
    call = {'model': model, 'messages': messages}
    response = await client.chat.completions.create(
        model=model, messages=messages, response_format={'type': 'json_object'},
        temperature=0.2, max_tokens=8192, timeout=600,
    )
    call.update(model=response.model, response=response.choices[0].message.model_dump(exclude_none=True),
                finish_reason=response.choices[0].finish_reason,
                usage=response.usage.model_dump() if response.usage else {})
    (folder / f'{name}_call.json').write_text(json.dumps(call, ensure_ascii=False, indent=2))
    return response.choices[0].message.content


async def run_single_round(
    round_num: int, team: TeamConfig, client, model: str, provider: str, orch, namespace: str,
    started: datetime, memory: SharedMemory, context: dict, folder: Path, ground_truth: dict, trace: Trace,
):
    """Run one diagnosis round with the given team, return RoundResult."""
    print(f'\n{"="*80}')
    print(f'ROUND {round_num} — team: {", ".join(team.ids)}')
    print(f'{"="*80}\n')

    def save(name, value):
        (folder / f'round{round_num}_{name}').write_text(json.dumps(value, ensure_ascii=False, indent=2))

    diagnosis_started = datetime.now(timezone.utc).isoformat()
    services = collect_services(orch, namespace, memory, context, diagnosis_started)
    current_stage.set(f'round{round_num}')
    round_id = f'{context["problem_id"]}/round{round_num}/' + folder.name
    round_start_time = time.time()

    save('metadata.json', {'round_id': round_id, 'started_at': diagnosis_started, 'context': context, 'team': team.ids})

    # Memory retrieval
    experiences = memory.query(context=context, services=services, before=diagnosis_started)
    save('memory_retrieval.json', experiences)
    print(f'Round {round_num}: Retrieved {len(experiences)} prior experiences.', flush=True)
    trace.section(f'round{round_num}', 'Round start',
                  f"Team: {', '.join(team.ids)}\n\n检索到 {len(experiences)} 条历史经验。\n",
                  {'team': team.ids, 'experiences': [e['round_id'] for e in experiences]})

    # LLM call recorder
    original_create = client.chat.completions.create

    async def record(**kwargs):
        if provider == 'deepseek' and kwargs.get('tool_choice') == 'required':
            kwargs['tool_choice'] = 'auto'
        result = await original_create(**kwargs)
        return result

    client.chat.completions.create = record

    # Run experts in parallel
    print(f"Round {round_num}: Running {len(team)} experts in parallel...", flush=True)
    agents = [ExpertAgent(role, client, model, namespace, started) for role in team.roles]
    expert_outputs, successes, errors = await diagnose_team(
        agents, context, services, experiences, workspace_prefix=context['problem_id'], max_steps=8
    )
    client.chat.completions.create = original_create
    save('expert_outputs.json', expert_outputs)

    if successes:
        save('evidence.json', {r: [{'root_cause': c.root_cause, 'evidence': list(c.evidence)}
                                    for c in cands] for r, cands in successes.items()})

    for role_id, output in expert_outputs.items():
        trace.section(f'round{round_num}', f'Expert output: {role_id}', expert_output_summary(output))

    # Workspace
    workspace = build_workspace(expert_outputs)
    save('workspace_initial.json', workspace)
    print(f"Round {round_num}: {len(workspace['candidates'])} candidates merged.", flush=True)
    trace.section(f'round{round_num}', 'Workspace initial',
                  candidates_table(workspace) + '\n\n' + gaps_list(workspace))

    # Workspace assessment
    print(f"Round {round_num}: Assessing shared evidence...", flush=True)
    current_stage.set(f'round{round_num}_workspace_assessment')
    try:
        workspace = await assess_workspace(expert_outputs,
                                          lambda m: llm_call(client, model, folder, f'workspace_assessment_round{round_num}', m))
    except Exception as exc:
        workspace['assessment_error'] = {'type': type(exc).__name__, 'message': str(exc)}
        save('workspace_assessment_error.json', workspace['assessment_error'])
    save('workspace_after_assessment.json', workspace)
    trace.section(f'round{round_num}', 'Workspace after assessment',
                  candidates_table(workspace) + '\n\n' + gaps_list(workspace))

    # Memory calibration
    if not workspace.get('assessment_error') and workspace['candidates'] and experiences:
        print(f'Round {round_num}: Applying memory calibration ({len(experiences)} experiences)...', flush=True)
        current_stage.set(f'round{round_num}_memory_calibration')
        before = workspace
        try:
            workspace = await calibrate_workspace(
                workspace, round_id=round_id, started_at=diagnosis_started, context=context, services=services,
                experiences=experiences,
                llm_call=lambda m: llm_call(client, model, folder, f'memory_calibration_round{round_num}', m)
            )
        except Exception as exc:
            workspace['calibration_error'] = {'type': type(exc).__name__, 'message': str(exc)}
            save('memory_calibration_error.json', workspace['calibration_error'])
        trace.section(f'round{round_num}', 'Memory calibration', candidates_table(workspace, before))
    else:
        if not experiences:
            print(f'Round {round_num}: Skipping calibration (no prior experiences).', flush=True)
        elif not workspace['candidates']:
            print(f'Round {round_num}: Skipping calibration (no candidates).', flush=True)
    save('workspace_final.json', workspace)

    # External confirmation (optional, for memory recording)
    confirmation = None
    if workspace['candidates'] and not workspace.get('assessment_error'):
        try:
            confirmation = external_confirmation(workspace, ground_truth)
            save('external_confirmation.json', confirmation)
            print(f'Round {round_num}: Correct = {confirmation["correct"]}', flush=True)
        except Exception as exc:
            print(f'Round {round_num}: External confirmation failed: {exc}', flush=True)

    # Record to shared memory (if confirmed)
    if confirmation and confirmation['correct']:
        record = memory.record_round(
            round_id, started_at=diagnosis_started, context=context, selected_roles=team.ids,
            services=services, workspace=workspace, ground_truth=ground_truth
        )
        save('shared_memory_record.json', record)

    # Diagnostics
    save('tool_results.json', {a.role.id: a.tool_results for a in agents})
    save('gap_checks.json', {a.role.id: a.gap_checks for a in agents})
    for agent in agents:
        trace.section(f'round{round_num}', f'Tool results: {agent.role.id}',
                      tool_results_summary(agent.tool_results))

    # Accounting
    queries = sum(len(a.tool_results) for a in agents)
    seconds = time.time() - round_start_time

    print(f'\nRound {round_num} done → {folder / f"round{round_num}_workspace_final.json"}')
    return RoundResult(round_num=round_num, team=team, workspace=workspace, errors=errors,
                       queries=queries, seconds=seconds)


async def run_problem(problem_id: str, provider: str, model: str, max_rounds: int,
                     memory: SharedMemory, pool, client, output_root: Path):
    """Run diagnosis on one problem, return {results, error}."""
    print(f'\n{"="*80}')
    print(f'Problem: {problem_id}')
    print(f'{"="*80}\n')

    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    folder = output_root / problem_id / stamp
    folder.mkdir(parents=True, exist_ok=True)

    ground_truth = GT.get(problem_id)
    if not ground_truth or 'error' in ground_truth:
        err = ground_truth.get('error', 'not in ground truth table') if ground_truth else 'not in ground truth table'
        print(f'Skipping {problem_id}: {err}')
        return {'error': err}

    trace = Trace(folder)
    trace.wrap_client(client, provider)

    registry = ProblemRegistry()
    problem = registry.get_problem_instance(problem_id)
    orch = Orchestrator(problem_id=problem_id, results_dir=folder)
    orch.init_problem(problem_id)
    namespace = problem.namespace
    context = {'application': ground_truth.get('application') or problem.app.name, 'namespace': namespace, 'problem_id': problem_id}

    def save(name, value):
        (folder / name).write_text(json.dumps(value, ensure_ascii=False, indent=2))

    save('model_config.json', {'provider': provider, 'model': model, 'max_rounds': max_rounds})
    save('ground_truth.json', ground_truth)

    # Inject fault
    diagnosis_started = datetime.now(timezone.utc)
    orch.session.problem.inject_fault()
    orch.session.start()
    atexit.register(exit_cleanup_fault, orch.session.problem)

    try:
        # Initial team selection
        services = collect_services(orch, namespace, memory, context, diagnosis_started.isoformat())
        experiences = memory.query(context=context, services=services, before=diagnosis_started.isoformat())
        current_stage.set('team_selection')
        try:
            team, selection = await select_initial_team(
                pool, context=context, services=services, experiences=experiences,
                llm_call=lambda m: llm_call(client, model, folder, 'team_selection', m))
        except Exception as exc:
            team = TeamConfig.default(pool)
            selection = {'method': 'fallback_all', 'error': {'type': type(exc).__name__, 'message': str(exc)}}
        save('team_selection.json', {**selection, 'team': team.ids})
        print(f'Initial team ({selection["method"]}): {", ".join(team.ids)}', flush=True)
        trace.section('team_selection', 'Team selection',
                      f"Method: {selection['method']}\n\n{len(team.ids)} roles: {', '.join(team.ids)}\n",
                      {'method': selection['method'], 'team': team.ids})

        # Multi-round loop
        results, decisions = [], []
        for round_num in range(1, max_rounds + 1):
            result = await run_single_round(round_num, team, client, model, provider, orch, namespace,
                                           diagnosis_started, memory, context, folder, ground_truth, trace)
            results.append(result)

            if round_num >= max_rounds:
                print(f'Reached max rounds ({max_rounds}), stopping.', flush=True)
                break

            # Stop/Adjust
            current_stage.set(f'stop_adjust_round{round_num}')
            experiences_for_adjust = memory.query(context=context, services=services, before=diagnosis_started.isoformat())
            decision = await assess_stop_adjust(
                StopAdjustInput(workspace=result.workspace, team=team, round_num=round_num, max_rounds=max_rounds,
                                pool=pool, experiences=experiences_for_adjust, errors=result.errors),
                llm_call=lambda m: llm_call(client, model, folder, f'stop_adjust_round{round_num}', m)
            )
            decisions.append(decision)
            save(f'stop_adjust_round{round_num}.json', {
                'action': decision.action, 'delta_hat': decision.delta_hat, 'reasoning': decision.reasoning,
                'error': decision.error, 'gaps': decision.gaps, 'recruitment': decision.recruitment,
                'actions': [{'op': a.op, 'role_id': a.role_id, 'source': a.source, 'reason': a.reason}
                            for a in decision.adjust_actions],
                'next_team': decision.next_team.ids if decision.next_team else None,
                'delta_detail': decision.delta_detail,
            })
            print(f'Stop/Adjust: {decision.reasoning}', flush=True)
            trace.section(f'stop_adjust_round{round_num}', 'Stop/Adjust',
                          f"**Action**: {decision.action}\n\n**Δ̂**: {decision.delta_hat}\n\n{decision.reasoning}\n",
                          {'action': decision.action, 'delta_detail': decision.delta_detail})

            if decision.action in ('fail', 'stop'):
                print(f'Round {round_num} ended: {decision.action}', flush=True)
                break

            team = decision.next_team

        # Native eval
        orch.session.end()
        final = next((r for r in reversed(results) if r.scored), None)
        top1 = final.top1 if final else None
        submission = {'system_level': top1['system_level'], 'fault_type': top1['fault_type']} if top1 else {}
        orch.session.set_solution(submission)
        native = orch.session.problem.eval(submission, [], orch.session.get_duration())

        # Save results
        extras = run_result.extra_results(native, truth=ground_truth, rounds=results, decisions=decisions,
                                         usage=trace.usage, provider=provider, model=model, max_rounds=max_rounds)
        merged = {**native, **extras}
        save('run_summary.json', merged)
        run_result.write_result_md(folder, problem_id, merged)

        print(f'\n{problem_id}: {"✓" if merged["success"] else "✗"} after {len(results)} rounds')
        print(f'  RCA Succ. (Stratus): {merged["rca_succ_stratus"]}')
        print(f'  Tokens: {merged["in_tokens"]} in / {merged["out_tokens"]} out / {merged["reasoning_tokens"]} reasoning')
        print(f'  Steps: {merged["steps"]}, TTA: {merged["TTA"]:.1f}s')
        return merged

    except Exception as exc:
        print(f'{problem_id}: FAILED {type(exc).__name__}: {exc}', flush=True)
        import traceback
        traceback.print_exc()
        return {'error': f'{type(exc).__name__}: {exc}'}

    finally:
        if orch.session and orch.session.problem:
            orch.session.problem.recover_fault()
            atexit.unregister(exit_cleanup_fault)
            orch.session.problem.app.cleanup()
        if hasattr(orch, 'prometheus'):
            orch.prometheus.teardown()


async def main(provider, problem_ids, max_rounds, memory_path):
    settings = dotenv_values(BASE_PARENT_DIR / '.env')
    prefix = provider.upper()
    api_key, base_url, model = settings[f'{prefix}_API_KEY'], settings[f'{prefix}_BASE_URL'], settings[f'{prefix}_MODEL']
    memory = SharedMemory(memory_path or RESULTS_DIR / 'shared_memory')
    pool_path = memory.path / 'expert_pool.yaml'
    pool = load_expert_pool(pool_path if pool_path.exists() else None)

    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    output_root = RESULTS_DIR / 'diagnosis_runs' / stamp
    output_root.mkdir(parents=True, exist_ok=True)

    async with AsyncOpenAI(api_key=api_key, base_url=base_url, max_retries=1) as client:
        rows = []
        for pid in problem_ids:
            result = await run_problem(pid, provider, model, max_rounds, memory, pool, client, output_root)
            rows.append(run_result.batch_row(pid, result if 'error' not in result else None,
                                            result.get('error')))

    # Batch summary
    if len(rows) > 1:
        batch = run_result.write_batch_summary(output_root, rows,
                                              {'provider': provider, 'model': model, 'max_rounds': max_rounds,
                                               'timestamp': stamp})
        print(f'\n{"="*80}')
        print(f'Batch: {batch["success_rate"]:.1%} success ({batch["completed"]}/{batch["problems"]} problems)')
        print(f'  RCA Succ. (Stratus): {batch["rca_succ_stratus_mean"]}')
        print(f'  Total: {batch["total_in_tokens"]} in / {batch["total_out_tokens"]} out')
        print(f'  Avg: {batch["avg_TTA"]:.1f}s TTA, {batch["avg_steps"]:.1f} steps, {batch["avg_rounds"]:.1f} rounds')
        print(f'{"="*80}')
    print(f'\nResults: {output_root}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provider', choices=['qwen', 'deepseek'], default='qwen')
    parser.add_argument('--problems', help='Comma-separated problem IDs, or "all" for every analysis problem')
    parser.add_argument('--problem', help='Single problem ID (shorthand for --problems <id>)')
    parser.add_argument('--max-rounds', type=int, default=5, help='Maximum rounds per problem (default: 5)')
    parser.add_argument('--memory-path', help='Shared memory directory (default: aiopslab/data/results/shared_memory)')
    args = parser.parse_args()

    if args.problem:
        problem_ids = [args.problem]
    elif args.problems == 'all':
        problem_ids = sorted(GT.keys())
    elif args.problems:
        problem_ids = args.problems.split(',')
    else:
        parser.error('Provide --problem <id> or --problems <id1,id2,...> or --problems all')

    print(f'Running {len(problem_ids)} problem(s) with max {args.max_rounds} rounds each')
    asyncio.run(main(args.provider, problem_ids, args.max_rounds, args.memory_path))
