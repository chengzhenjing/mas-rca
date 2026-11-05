"""Run two consecutive rounds of six-expert team diagnosis to test memory calibration.

Round 1: LLM picks a team from the expert pool (using shared memory) → workspace → external confirmation → shared memory
Stop/Adjust: G1/G3 gaps recruit pool roles or new targeted roles (persisted into the pool)
Round 2: adjusted team → workspace → memory calibration → external confirmation
"""

import argparse
import asyncio
import atexit
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from dotenv import dotenv_values
from openai import AsyncOpenAI

from aiopslab.multi_agent.diagnosis import ExpertAgent, diagnose_team
from aiopslab.multi_agent.experts import TeamConfig, load_expert_pool
from aiopslab.multi_agent.stop_adjust import StopAdjustInput, assess_stop_adjust
from aiopslab.multi_agent.team_selection import select_initial_team
from aiopslab.multi_agent.evidence_workspace import build_workspace, assess_workspace
from aiopslab.multi_agent.shared_memory import SharedMemory, calibrate_workspace, external_confirmation
from aiopslab.multi_agent.service_metadata import collect_service_metadata
from aiopslab.multi_agent.trace import Trace, current_stage, candidates_table, gaps_list, expert_output_summary, tool_results_summary
from aiopslab.multi_agent.run_result import save_run_result
from aiopslab.orchestrator import Orchestrator
from aiopslab.orchestrator.orchestrator import exit_cleanup_fault
from aiopslab.paths import BASE_PARENT_DIR, RESULTS_DIR


@dataclass
class RoundResult:
    """Everything produced by one diagnosis round, used to drive team adjustment."""
    round_num: int
    team: TeamConfig
    workspace: dict
    errors: dict = field(default_factory=dict)   # role_id -> error info
    confirmed: bool | None = None                 # None if external confirmation was skipped

    @property
    def failed_roles(self) -> list[str]:
        return list(self.errors)

    @property
    def top1(self) -> dict | None:
        if not self.workspace.get('candidates'):
            return None
        return max(self.workspace['candidates'].values(),
                   key=lambda c: c.get('confidence') or 0)

    @property
    def remaining_gaps(self) -> list[dict]:
        return self.workspace.get('gaps', [])


def collect_services(orch, namespace, memory, context, before):
    baseline = memory.latest_services(
        context={'application': context['application'], 'namespace': namespace}, before=before)
    serialize = orch.kubectl.apps_v1_api.api_client.sanitize_for_serialization
    return collect_service_metadata(
        serialize(orch.kubectl.apps_v1_api.list_namespaced_deployment(namespace).items),
        serialize(orch.kubectl.core_v1_api.list_namespaced_pod(namespace).items),
        serialize(orch.kubectl.core_v1_api.list_namespaced_service(namespace).items),
        previous=baseline['services'] if baseline else None,
        baseline_round_id=baseline['round_id'] if baseline else None,
    )


def make_llm_call(client, model, folder):
    """JSON-mode LLM call that logs request/response to <folder>/<name>_call.json."""
    async def llm_call(messages, name):
        call = {'requested_model': model, 'messages': messages}
        response = await client.chat.completions.create(
            model=model, messages=messages, response_format={'type': 'json_object'},
            temperature=0.2, max_tokens=8192, timeout=600,
        )
        call.update(model=response.model, response=response.choices[0].message.model_dump(exclude_none=True),
                    finish_reason=response.choices[0].finish_reason,
                    usage=response.usage.model_dump() if response.usage else {})
        (folder / f'{name}_call.json').write_text(json.dumps(call, ensure_ascii=False, indent=2))
        return response.choices[0].message.content
    return llm_call


async def run_single_round(
    round_num: int,
    team: TeamConfig,
    client,
    model: str,
    provider: str,
    orch,
    namespace: str,
    service: str,
    started: datetime,
    memory: SharedMemory,
    context: dict,
    folder,
    ground_truth: dict,
    trace: Trace,
    task_description: str | None = None,
    max_steps: int = 8,
) -> RoundResult:
    """Run one diagnosis round with the given team and return a RoundResult."""
    print(f'\n{"="*80}')
    print(f'ROUND {round_num} — team: {team}')
    print(f'{"="*80}\n')

    calls = []
    agents: list[ExpertAgent] = []

    def save(name, value):
        (folder / f'round{round_num}_{name}').write_text(
            json.dumps(value, ensure_ascii=False, indent=2)
        )

    diagnosis_started = datetime.now(timezone.utc).isoformat()
    services = collect_services(orch, namespace, memory, context, diagnosis_started)
    current_stage.set(f'round{round_num}')

    round_id = f'scale-pod-team-round{round_num}/' + folder.name
    save('metadata.json', {
        'round_id': round_id,
        'started_at': diagnosis_started,
        'context': context,
        'services': services,
        'team': team.ids,
    })

    # ── Memory retrieval ──────────────────────────────────────────────── #
    experiences = memory.query(context=context, services=services, before=diagnosis_started)
    save('memory_retrieval.json', experiences)
    print(f'Round {round_num}: Retrieved {len(experiences)} prior experiences from memory.', flush=True)
    trace.section(f'round{round_num}', 'Round start',
                  f"Team: {', '.join(team.ids)}\n\n检索到 {len(experiences)} 条历史经验。\n",
                  {'team': team.ids, 'experiences': [e['round_id'] for e in experiences]})

    # ── LLM call recorder ─────────────────────────────────────────────── #
    original_create = client.chat.completions.create

    async def record(**kwargs):
        if provider == 'deepseek' and kwargs.get('tool_choice') == 'required':
            kwargs['tool_choice'] = 'auto'
        request = json.loads(json.dumps(kwargs['messages']))
        result = await original_create(**kwargs)
        calls.append({
            'messages': request,
            'model': result.model,
            'tool_choice': kwargs.get('tool_choice'),
            'tools_enabled': bool(kwargs.get('tools')),
            'response': result.choices[0].message.model_dump(exclude_none=True),
            'finish_reason': result.choices[0].finish_reason,
            'usage': result.usage.model_dump() if result.usage else {},
        })
        save('model_calls.json', calls)
        print(f"Round {round_num} - call {len(calls)}: {request[0]['content'].splitlines()[0][:80]}...", flush=True)
        return result

    client.chat.completions.create = record

    # ── Parallel diagnosis ────────────────────────────────────────────── #
    print(f"Round {round_num}: Running {len(team)} experts in parallel...", flush=True)
    agents = [ExpertAgent(role, client, model, namespace, started) for role in team.roles]

    task = task_description or (
        f'诊断命名空间 {namespace} 中的社交网络服务异常。'
        f'本次实验部署于 {started.isoformat()} 开始，注意区分之前的历史事件。'
        '请自行按职责取证，判断并输出一个或多个有证据依据的组件+故障层级+类型候选；'
        '各候选分别列出支持/反驳观测、可执行且能影响排序的缺口、原始置信度。'
        '组件用namespace/kind/name标识，缺口可用compare_with指定同一组件上的替代候选层级和类型。'
        '不输出诊断状态或可证伪观测字段。'
    )

    team_result = await diagnose_team(agents, task, max_steps=max_steps)
    successes = {r: v for r, v in team_result.items() if not isinstance(v, BaseException)}
    errors = {r: {'type': type(v).__name__, 'message': str(v)}
              for r, v in team_result.items() if isinstance(v, BaseException)}
    save('errors.json', errors)

    # ── Build expert outputs ──────────────────────────────────────────── #
    scope = {'namespace': namespace, 'started_at': started.isoformat()}
    expert_outputs = {}
    for role_id, value in team_result.items():
        if isinstance(value, BaseException):
            expert_outputs[role_id] = {'scope': scope, 'candidates': [],
                                       'error': errors[role_id]}
        else:
            expert_outputs[role_id] = {'scope': scope, 'candidates': [{
                'root_cause': c.root_cause,
                'evidence': list(c.evidence),
                'evidence_gaps': list(c.evidence_gaps),
                'raw_confidence': c.raw_confidence,
            } for c in value]}
    save('expert_outputs.json', expert_outputs)

    if successes:
        save('evidence.json', {
            r: [{'root_cause': c.root_cause, 'evidence': list(c.evidence)} for c in cands]
            for r, cands in successes.items()
        })

    # Trace: expert outputs
    for role_id, output in expert_outputs.items():
        trace.section(f'round{round_num}', f'Expert output: {role_id}', expert_output_summary(output))

    # ── Workspace ─────────────────────────────────────────────────────── #
    workspace = build_workspace(expert_outputs)
    save('workspace_initial.json', workspace)
    print(f"Round {round_num}: {len(workspace['candidates'])} candidates merged.", flush=True)
    trace.section(f'round{round_num}', 'Workspace initial', candidates_table(workspace) + '\n\n' + gaps_list(workspace))

    async def llm_call(messages, name='workspace_assessment'):
        call = {'requested_model': model, 'messages': messages}
        save(name + '_call.json', call)
        response = await client.chat.completions.create(
            model=model, messages=messages,
            response_format={'type': 'json_object'},
            temperature=0.2, max_tokens=8192, timeout=600,
        )
        call.update(
            model=response.model,
            response=response.choices[0].message.model_dump(exclude_none=True),
            finish_reason=response.choices[0].finish_reason,
            usage=response.usage.model_dump() if response.usage else {}
        )
        save(name + '_call.json', call)
        return response.choices[0].message.content

    print(f"Round {round_num}: Assessing shared evidence...", flush=True)
    current_stage.set(f'round{round_num}_workspace_assessment')
    try:
        workspace = await assess_workspace(expert_outputs, llm_call)
    except Exception as exc:
        workspace['assessment_error'] = {'type': type(exc).__name__, 'message': str(exc)}
        save('workspace_assessment_error.json', workspace['assessment_error'])
    save('workspace_after_assessment.json', workspace)
    trace.section(f'round{round_num}', 'Workspace after assessment',
                  candidates_table(workspace) + '\n\n' + gaps_list(workspace))

    # ── Memory calibration ────────────────────────────────────────────── #
    if not workspace.get('assessment_error') and workspace['candidates'] and experiences:
        print(f'Round {round_num}: Applying memory calibration ({len(experiences)} experiences)...', flush=True)
        current_stage.set(f'round{round_num}_memory_calibration')
        before = workspace
        try:
            workspace = await calibrate_workspace(
                workspace, round_id=round_id, started_at=diagnosis_started,
                context=context, services=services,
                experiences=experiences, llm_call=lambda m: llm_call(m, 'memory_calibration')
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

    # ── External confirmation ─────────────────────────────────────────── #
    confirmed = None
    if workspace['candidates'] and not workspace.get('assessment_error'):
        print(f'Round {round_num}: Running external confirmation...', flush=True)
        confirmation = external_confirmation(workspace, ground_truth)
        save('external_confirmation.json', confirmation)
        confirmed = confirmation['correct']
        print(f'Round {round_num}: Correct = {confirmed}', flush=True)

        record = memory.record_round(
            round_id, started_at=diagnosis_started, context=context,
            selected_roles=team.ids, services=services,
            workspace=workspace, ground_truth=ground_truth
        )
        save('shared_memory_record.json', record)

    # ── Diagnostics ───────────────────────────────────────────────────── #
    save('tool_results.json', {a.role.id: a.tool_results for a in agents})
    save('gap_checks.json', {a.role.id: a.gap_checks for a in agents})
    for agent in agents:
        trace.section(f'round{round_num}', f'Tool results: {agent.role.id}',
                      tool_results_summary(agent.tool_results))

    print(f'\nRound {round_num} done → {folder / f"round{round_num}_workspace_final.json"}')
    return RoundResult(
        round_num=round_num,
        team=team,
        workspace=workspace,
        errors=errors,
        confirmed=confirmed,
    )


async def main(provider='qwen', memory_path=None, max_rounds=2):
    settings = dotenv_values(BASE_PARENT_DIR / '.env')
    prefix = provider.upper()
    api_key = settings[f'{prefix}_API_KEY']
    base_url = settings[f'{prefix}_BASE_URL']
    model = settings[f'{prefix}_MODEL']

    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    folder = RESULTS_DIR / 'two_rounds_test' / stamp
    folder.mkdir(parents=True, exist_ok=True)
    memory = SharedMemory(memory_path or RESULTS_DIR / 'shared_memory')
    # The expert pool persists across incidents so targeted roles created by Stop/Adjust can be reused.
    pool_path = memory.path / 'expert_pool.yaml'
    pool = load_expert_pool(pool_path if pool_path.exists() else None)
    trace = Trace(folder)

    def save(name, value):
        (folder / name).write_text(json.dumps(value, ensure_ascii=False, indent=2))

    save('model_config.json', {'provider': provider, 'base_url': base_url, 'model': model})

    orch = Orchestrator()
    orch.register_agent(None, name='multi-round-team')
    started = datetime.now(timezone.utc)
    save('deployment_scope.json', {'namespace': 'test-social-network', 'started_at': started.isoformat()})

    try:
        orch.init_problem('scale_pod_zero_social_net-analysis-1')
        problem = orch.session.problem
        namespace = problem.namespace
        service = problem.faulty_service

        deployment = orch.kubectl.get_deployment(service, namespace)
        endpoints = orch.kubectl.core_v1_api.read_namespaced_endpoints(service, namespace)
        addresses = [a.ip for subset in (endpoints.subsets or []) for a in (subset.addresses or [])]
        validation = {'desired_replicas': deployment.spec.replicas, 'ready_endpoint_addresses': addresses}
        save('fault_validation.json', validation)
        if deployment.spec.replicas != 0 or addresses:
            raise RuntimeError('Scale-to-zero fault was not reproduced.')

        context = {'application': 'social-network', 'namespace': namespace, 'symptom': '社交网络服务异常'}
        ground_truth = {
            'component': {'namespace': namespace, 'kind': 'Deployment', 'name': service},
            'system_level': 'Virtualization',
            'fault_type': 'Operation Error',
        }

        async with AsyncOpenAI(api_key=api_key, base_url=base_url, max_retries=1) as client:
            trace.wrap_client(client, provider)
            common = dict(client=client, model=model, provider=provider, orch=orch,
                          namespace=namespace, service=service, started=started,
                          memory=memory, context=context, folder=folder,
                          ground_truth=ground_truth, trace=trace)

            llm_call = make_llm_call(client, model, folder)

            # ── Initial team: LLM selects from the pool using memory ──── #
            now = datetime.now(timezone.utc).isoformat()
            services = collect_services(orch, namespace, memory, context, now)
            experiences = memory.query(context=context, services=services, before=now)
            current_stage.set('team_selection')
            try:
                team1, selection = await select_initial_team(
                    pool, context=context, services=services, experiences=experiences,
                    llm_call=lambda m: llm_call(m, 'team_selection'))
            except Exception as exc:
                team1 = TeamConfig.default(pool)
                selection = {'method': 'fallback_all', 'error': {'type': type(exc).__name__, 'message': str(exc)}}
            save('team_selection.json', {**selection, 'team': team1.ids})
            print(f'Initial team ({selection["method"]}): {team1}', flush=True)
            trace.section('team_selection', 'Team selection result',
                          f"Method: `{selection['method']}`\n\n选定 {len(team1.ids)} 个角色：{', '.join(team1.ids)}\n",
                          {**selection, 'team': team1.ids})

            result1 = await run_single_round(round_num=1, team=team1, **common)

            # ── Stop / Adjust ─────────────────────────────────────────── #
            current_stage.set('stop_adjust_round1')
            decision = await assess_stop_adjust(
                StopAdjustInput(workspace=result1.workspace, team=team1, round_num=1,
                                max_rounds=max_rounds, pool=pool, experiences=experiences,
                                errors=result1.errors),
                llm_call=lambda m: llm_call(m, 'stop_adjust'))
            save('stop_adjust_round1.json', {
                'action': decision.action, 'delta_hat': decision.delta_hat, 'reasoning': decision.reasoning,
                'error': decision.error,
                'gaps': decision.gaps, 'recruitment': decision.recruitment,
                'actions': [{'op': a.op, 'role_id': a.role_id, 'source': a.source, 'gap_id': a.gap_id,
                             'reason': a.reason, 'description': a.role.description if a.role else None}
                            for a in decision.adjust_actions],
                'next_team': decision.next_team.ids if decision.next_team else None,
                'delta_detail': decision.delta_detail,
            })
            print(f'Stop/Adjust: {decision.reasoning}', flush=True)
            trace.section('stop_adjust_round1', 'Stop/Adjust decision',
                          f"**Action**: `{decision.action}`\n\n"
                          f"**Reasoning**: {decision.reasoning}\n\n"
                          f"**Δ̂**: {decision.delta_hat}\n\n"
                          + (f"**Next team**: {', '.join(decision.next_team.ids)}\n\n" if decision.next_team else ''),
                          {'action': decision.action, 'delta_detail': decision.delta_detail,
                           'gaps': decision.gaps, 'actions': [
                               {'op': a.op, 'role_id': a.role_id, 'source': a.source, 'reason': a.reason}
                               for a in decision.adjust_actions]})
            if decision.action == 'fail':
                print(f'Round 1 failed, not continuing: {decision.error}')
                return
            if decision.action == 'stop':
                print(f'Stopped after round 1: {decision.provenance}')
                return
            if decision.next_pool is not None and len(decision.next_pool.roles) > len(pool.roles):
                pool = decision.next_pool
                pool.dump(pool_path)
            team2 = decision.next_team

            # ── Round 2 ───────────────────────────────────────────────── #
            print(f'\n{"="*80}')
            print(f'Starting Round 2 with team: {team2}')
            print(f'{"="*80}\n')
            result2 = await run_single_round(round_num=2, team=team2, **common)

        print(f'\n{"="*80}')
        print('TWO ROUNDS TEST COMPLETED')
        print(f'{"="*80}')
        print(f'Results: {folder}')
        print(f'Round 1 — candidates: {len(result1.workspace["candidates"])}, '
              f'correct: {result1.confirmed}, gaps: {len(result1.remaining_gaps)}')
        print(f'Round 2 — candidates: {len(result2.workspace["candidates"])}, '
              f'correct: {result2.confirmed}, gaps: {len(result2.remaining_gaps)}')

    finally:
        if orch.session and orch.session.problem:
            orch.session.problem.recover_fault()
            atexit.unregister(exit_cleanup_fault)
            orch.session.problem.app.cleanup()
        if hasattr(orch, 'prometheus'):
            orch.prometheus.teardown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provider', choices=['qwen', 'deepseek'], default='qwen')
    parser.add_argument('--memory-path', help='Markdown memory directory.')
    parser.add_argument('--max-rounds', type=int, default=2)
    args = parser.parse_args()
    asyncio.run(main(args.provider, args.memory_path, args.max_rounds))
