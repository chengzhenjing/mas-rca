"""Multi-round RCA diagnosis on AIOpsLab analysis problems, one problem or a batch.

Each problem is one incident: team selection → up to --max-rounds rounds of
(parallel experts → workspace assessment → memory calibration → Stop/Adjust), ending when
Stop/Adjust stops, fails, or the round budget is used. The final top-1 is scored by the
problem's native eval(); the incident is written to shared memory once, after it ends.

Usage:
  python run_diagnosis.py --problem scale_pod_zero_social_net-analysis-1 --max-rounds 3
  python run_diagnosis.py --problems all --max-rounds 5
  python run_diagnosis.py --problems id1,id2 --provider deepseek
  python run_diagnosis.py --problem <id> --team static     # ablation: all catalog experts, never adjusted
  python run_diagnosis.py --problem <id> --no-calibration  # ablation: keep assessed confidence, skip memory calibration
  python run_diagnosis.py --problem <id> --stop threshold --tau 0.8   # baseline: stop when top-1 confidence ≥ τ
  python run_diagnosis.py --problem <id> --no-memory       # ablation: no shared memory read or written

Output: aiopslab/data/results/diagnosis_runs/<stamp>/<problem_id>/
  <session_id>_<start>.json   AIOpsLab native session file, results extended with extra fields
  result.md                   readable result;  trace/  full LLM inputs and outputs
  round<N>_*.json             per-stage artifacts
Batch runs also write batch_summary.json / batch_summary.md in <stamp>/.
"""

import argparse
import asyncio
import atexit
import json
import re
import time
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from pathlib import Path

from dotenv import dotenv_values
from openai import AsyncOpenAI

from aiopslab.diagnosis_label_adapter import adapt_labels, observations_from_tool_results

from aiopslab.multi_agent import run_result
from aiopslab.multi_agent.diagnosis import DiagnosisOutputError, ExpertAgent, diagnose_team
from aiopslab.multi_agent.evidence_workspace import build_workspace, assess_workspace
from aiopslab.multi_agent.experts import TeamConfig, load_expert_pool
from aiopslab.multi_agent.run_result import RoundResult
from aiopslab.multi_agent.service_metadata import collect_service_metadata
from aiopslab.multi_agent.memory_retrieval import SemanticMemoryRetriever
from aiopslab.multi_agent.shared_memory import SharedMemory, calibrate_workspace, external_confirmation, observed_evidence
from aiopslab.multi_agent.stop_adjust import (STOP_RULES, TAU, EPSILON, LAMBDA, LOW_GAIN_ROUNDS,
                                              StopAdjustInput, assess_stop_adjust)
from aiopslab.multi_agent.team_selection import select_initial_team
from aiopslab.multi_agent.trace import (Trace, current_stage, candidates_table, gaps_list,
                                        expert_output_summary, tool_results_summary)
from aiopslab.orchestrator import Orchestrator
from aiopslab.orchestrator.orchestrator import exit_cleanup_fault
from aiopslab.paths import BASE_PARENT_DIR, RESULTS_DIR

# Built by scripts/extract_analysis_ground_truth.py from each problem's native eval().
GROUND_TRUTH = json.loads((Path(__file__).parent / 'aiopslab/multi_agent/analysis_ground_truth.json').read_text())
DEFAULT_CLASSIFICATION = 'system_layer'


def _slug(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')


def _dump(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def collect_services(orch, namespace, memory, context, before):
    # Without memory there is no earlier snapshot, so change sets stay unknown (None).
    baseline = memory and memory.latest_services(
        context={'application': context['application'], 'namespace': namespace}, before=before)
    serialize = orch.kubectl.apps_v1_api.api_client.sanitize_for_serialization
    return collect_service_metadata(
        serialize(orch.kubectl.apps_v1_api.list_namespaced_deployment(namespace).items),
        serialize(orch.kubectl.core_v1_api.list_namespaced_pod(namespace).items),
        serialize(orch.kubectl.core_v1_api.list_namespaced_service(namespace).items),
        previous=baseline['services'] if baseline else None,
        baseline_round_id=baseline['round_id'] if baseline else None,
    )


def make_llm_call(client, model, folder: Path):
    """JSON-mode call that also saves request/response to <folder>/<name>_call.json."""
    async def llm_call(messages, name, json_mode=True, max_tokens=8192):
        import asyncio
        kwargs = {'model': model, 'messages': messages, 'temperature': 0.2,
                  'max_tokens': max_tokens, 'timeout': 600}
        if json_mode:
            kwargs['response_format'] = {'type': 'json_object'}

        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = await client.chat.completions.create(**kwargs)
                _dump(folder / f'{name}_call.json', {
                    'requested_model': model, 'messages': messages, 'json_mode': json_mode, 'model': response.model,
                    'generation_options': {k: kwargs[k] for k in
                                           ('max_tokens', 'max_completion_tokens', 'extra_body') if k in kwargs},
                    'response': response.choices[0].message.model_dump(exclude_none=True),
                    'finish_reason': response.choices[0].finish_reason,
                    'usage': response.usage.model_dump() if response.usage else {}})
                return response.choices[0].message.content
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # 1s, 2s, 4s
                    print(f'[{name}] API 调用失败（尝试 {attempt + 1}/{max_retries}）: {type(e).__name__}', flush=True)
                    print(f'  等待 {wait_time}s 后重试...', flush=True)
                    await asyncio.sleep(wait_time)
                else:
                    print(f'[{name}] API 调用失败（所有 {max_retries} 次重试都失败）', flush=True)
                    raise
    return llm_call


def ground_truth_for(problem_id: str, namespace: str) -> dict:
    row = GROUND_TRUTH[problem_id]
    if 'error' in row:
        raise ValueError(f'No ground truth: {row["error"]}')
    service = row.get('faulty_service')
    # AIOpsLab names the faulty service, not its kind; every analysis problem injects into a Deployment.
    component = {'namespace': namespace, 'kind': 'Deployment', 'name': service} if service else None
    return {'component': component, 'system_level': row['system_level'], 'fault_type': row['fault_type']}


async def run_round(n, team, *, client, model, orch, namespace, started, memory, context, experiences,
                    incident_id, folder, trace, llm_call, max_steps=8, calibrate=True, share_evidence=False,
                    previous_workspace=None, focus_gap=None) -> RoundResult:
    def save(name, value):
        _dump(folder / f'round{n}_{name}', value)

    print(f'\n{"=" * 80}\nROUND {n} — team: {", ".join(team.ids)}\n{"=" * 80}', flush=True)
    t0 = time.time()
    round_started = datetime.now(timezone.utc).isoformat()
    round_id = f'{incident_id}/round{n}'
    services = collect_services(orch, namespace, memory, context, round_started)
    # Assign responsibility once; the owner chooses the actual read-only queries.
    focus_owner = None
    if focus_gap and team.ids:
        focus_owner = next((p.get('agent_id') for p in focus_gap.get('proposals', [])
                            if p.get('agent_id') in team.ids), team.ids[0])
    save('metadata.json', {'round_id': round_id, 'started_at': round_started, 'context': context,
                           'team': team.ids, 'services': services,
                           'focus_gap': focus_gap, 'focus_owner': focus_owner})
    current_stage.set(f'round{n}')
    trace.section(f'round{n}', 'Round start', None,
                  {'team': team.ids, 'experiences': [e['round_id'] for e in experiences],
                   'focus_owner': focus_owner, 'focus_gap': focus_gap})

    agents = [ExpertAgent(role, client, model, namespace, started,
                          action_backend=getattr(orch, 'action_backend', None),
                          previous_workspace=previous_workspace if share_evidence else None,
                          focus_gap=focus_gap if role.id == focus_owner else None)
              for role in team.roles]
    task = (f'诊断命名空间 {namespace} 中的 {context["application_name"]} 服务异常。'
            f'本次实验部署于 {started.isoformat()} 开始，注意区分之前的历史事件。'
            '请自行按职责取证，判断并输出一个或多个有证据依据的组件+故障层级+类型候选；'
            '各候选分别列出支持/反驳观测、可执行且能影响排序的缺口、原始置信度。'
            '组件用namespace/kind/name标识，缺口可用compare_with指定同一组件上的替代候选层级和类型。'
            '不输出诊断状态或可证伪观测字段。')
    print(f'Round {n}: running {len(agents)} experts in parallel...', flush=True)
    team_result = await diagnose_team(agents, task, max_steps=max_steps)
    errors = {r: {'type': type(v).__name__, 'message': str(v),
                  'stage': 'output_validation' if isinstance(v, DiagnosisOutputError) else 'execution'}
              for r, v in team_result.items() if isinstance(v, BaseException)}
    scope = {'namespace': namespace, 'started_at': started.isoformat()}
    expert_outputs = {
        role: ({'scope': scope, 'candidates': [], 'error': errors[role]} if role in errors else
               {'scope': scope, 'candidates': [{'root_cause': c.root_cause, 'evidence': list(c.evidence),
                                                'evidence_gaps': list(c.evidence_gaps),
                                                'raw_confidence': c.raw_confidence} for c in value]})
        for role, value in team_result.items()}
    save('errors.json', errors)
    save('expert_outputs.json', expert_outputs)
    for role, output in expert_outputs.items():
        trace.section(f'round{n}', f'Expert output: {role}', expert_output_summary(output))

    workspace = build_workspace(expert_outputs)
    save('workspace_initial.json', workspace)
    trace.section(f'round{n}', 'Workspace initial', candidates_table(workspace) + '\n' + gaps_list(workspace))
    print(f'Round {n}: {len(workspace["candidates"])} candidates merged; assessing...', flush=True)

    current_stage.set(f'round{n}_workspace_assessment')
    try:
        workspace = await assess_workspace(
            expert_outputs,
            lambda m, name=f'round{n}_workspace_assessment': llm_call(m, name))
    except Exception as exc:
        workspace['assessment_error'] = {'type': type(exc).__name__, 'message': str(exc)}
    save('workspace_after_assessment.json', workspace)
    trace.section(f'round{n}', 'Workspace after assessment',
                  candidates_table(workspace) + '\n' + gaps_list(workspace),
                  {'assessment_error': workspace.get('assessment_error')})

    if not calibrate:
        # Ablation: confidence stays as assessed from this round's evidence alone.
        workspace = {**workspace, 'memory_calibration': {'method': 'disabled', 'round_ids': []}}
        print(f'Round {n}: memory calibration disabled', flush=True)
    elif not workspace.get('assessment_error') and workspace['candidates']:
        # Refresh recall after observations exist; initial recall only assists team selection.
        if memory is not None:
            experiences[:] = memory.query(context=context, services=services, before=round_started,
                                           observations=observed_evidence(workspace))
            save('memory_retrieval.json', experiences)
        print(f'Round {n}: independent review with {len(experiences)} historical experiences...', flush=True)
        current_stage.set(f'round{n}_memory_calibration')
        before = workspace
        try:
            workspace = await calibrate_workspace(
                workspace, round_id=round_id, started_at=round_started, context=context, services=services,
                experiences=experiences, llm_call=lambda m: llm_call(m, f'round{n}_memory_calibration'),
                tools=(orch.action_backend.tools if getattr(orch, 'action_backend', None) is not None else None))
        except Exception as exc:
            workspace = {**before, 'calibration_error': {'type': type(exc).__name__, 'message': str(exc)}}
        trace.section(f'round{n}', 'Memory calibration', candidates_table(workspace, before),
                      {'calibration_error': workspace.get('calibration_error'),
                       'method': (workspace.get('memory_calibration') or {}).get('method')})
    save('workspace_final.json', workspace)

    save('tool_results.json', {a.role.id: a.tool_results for a in agents})
    save('gap_checks.json', {a.role.id: a.gap_checks for a in agents})
    for agent in agents:
        trace.section(f'round{n}', f'Tool results: {agent.role.id}', tool_results_summary(agent.tool_results))
    result = RoundResult(round_num=n, team=team, workspace=workspace, errors=errors,
                         queries=sum(len(a.tool_results) for a in agents), seconds=time.time() - t0,
                         started_at=round_started)
    top = result.top1 if result.scored else None
    print(f'Round {n} done in {result.seconds:.0f}s; top-1: '
          + (f"{top['component']['name']} · {top['system_level']} + {top['fault_type']} ({top['confidence']})"
             if top else 'none (unscored)'), flush=True)
    return result


async def run_problem(problem_id, *, client, provider, model, max_rounds, memory, pool_path, folder,
                      team_mode='dynamic', calibrate=True, stop_rule='delta', tau=TAU,
                      share_evidence=True, classification=None, epsilon=EPSILON, label_adapter='off'):
    folder.mkdir(parents=True, exist_ok=True)
    trace = Trace(folder)
    original_create = trace.wrap_client(client, provider)
    llm_call = make_llm_call(client, model, folder)
    # Each incident starts from the selected catalog, regardless of saved expert pools.
    classification = classification or DEFAULT_CLASSIFICATION
    pool = load_expert_pool(classification=classification)
    orch = Orchestrator(results_dir=folder)
    orch.register_agent(None, name='multi-agent-rca')
    # Taken before deployment: experts treat events/logs earlier than this as history.
    started = datetime.now(timezone.utc)
    incident_id = f'incident-{folder.parent.parent.name}-{folder.parent.name}-{folder.name}'
    print(f'\n{"#" * 80}\n# {problem_id}\n{"#" * 80}', flush=True)
    try:
        orch.init_problem(problem_id)            # deploys, injects the fault, starts the workload
        problem = orch.session.problem
        namespace = problem.namespace
        truth = ground_truth_for(problem_id, namespace)
        app_name = getattr(problem.app, 'name', namespace)
        # No problem ID or fault name here: this context is shown to the LLMs.
        context = {'application': _slug(app_name), 'namespace': namespace, 'symptom': f'{app_name} 服务异常'}
        llm_context = {**context, 'application_name': app_name}
        _dump(folder / 'deployment_scope.json', {'namespace': namespace, 'started_at': started.isoformat(),
                                                 'incident_id': incident_id})
        _dump(folder / 'model_config.json', {'provider': provider, 'model': model, 'max_rounds': max_rounds,
                                                 'action_backend': 'aiopslab_native',
                                                 'team_mode': team_mode, 'calibration': calibrate,
                                                 'stop_rule': stop_rule, 'tau': tau if stop_rule == 'threshold' else None,
                                                 'reasoning_policy': {'mode': 'provider_default'},
                                                 'shared_memory': memory is not None,
                                                 'classification': classification,
                                                 'label_adapter': label_adapter,
                                                 'delta_policy': ({'version': 'current_gap_stable_low_gain_v1',
                                                                   'epsilon': epsilon, 'lambda': LAMBDA,
                                                                   'low_gain_rounds': LOW_GAIN_ROUNDS}
                                                                  if stop_rule == 'delta' else None)})
        orch.session.start()

        now = datetime.now(timezone.utc).isoformat()
        services = collect_services(orch, namespace, memory, context, now)
        # Initial recall for team selection; each scored round refreshes recall from observed symptoms.
        experiences = memory.query(context=context, services=services, before=now) if memory else []
        _dump(folder / 'memory_retrieval.json', experiences)
        current_stage.set('team_selection')
        if team_mode == 'static':
            # Every catalog expert, every round; targeted roles from earlier dynamic runs are left out.
            team = TeamConfig.from_roles(r for r in pool.roles if r.kind == 'domain')
            selection = {'method': 'static_all'}
        else:
            try:
                team, selection = await select_initial_team(pool, context=context, services=services,
                                                            experiences=experiences,
                                                            llm_call=lambda m: llm_call(m, 'team_selection'))
            except Exception as exc:
                team = TeamConfig.default(pool)
                selection = {'method': 'fallback_all', 'error': {'type': type(exc).__name__, 'message': str(exc)}}
        _dump(folder / 'team_selection.json', {**selection, 'team': team.ids})
        trace.section('team_selection', 'Team selection', None, {**selection, 'team': team.ids})
        print(f'Initial team ({selection["method"]}): {", ".join(team.ids)}', flush=True)

        rounds, decisions = [], []
        for n in range(1, max_rounds + 1):
            prev = rounds[-1] if rounds else None
            result = await run_round(n, team, client=client, model=model, orch=orch, namespace=namespace,
                                     started=started, memory=memory, context=llm_context, experiences=experiences,
                                     incident_id=incident_id, folder=folder, trace=trace, llm_call=llm_call,
                                     calibrate=calibrate, share_evidence=share_evidence,
                                     previous_workspace=prev.workspace if prev and share_evidence else None,
                                     focus_gap=decisions[-1].next_gap if decisions else None)
            rounds.append(result)
            prev = rounds[-2] if len(rounds) > 1 else None
            current_stage.set(f'stop_adjust_round{n}')
            decision = await assess_stop_adjust(
                StopAdjustInput(workspace=result.workspace, team=team, round_num=n, max_rounds=max_rounds,
                                pool=pool, experiences=experiences, errors=result.errors, epsilon=epsilon,
                                adjust_team=team_mode == 'dynamic', stop_rule=stop_rule, tau=tau,
                                previous_top1=prev.top1 if prev and prev.scored else None,
                                low_gain_streak_prev=(decisions[-1].delta_detail.get('low_gain_streak', 0)
                                                      if decisions else 0)),
                llm_call=lambda m: llm_call(m, f'stop_adjust_round{n}'),
                gain_llm_call=lambda m: llm_call(m, f'gap_gain_round{n}', max_tokens=4096))
            decisions.append(decision)
            _dump(folder / f'stop_adjust_round{n}.json', {
                'action': decision.action, 'forced': decision.forced, 'delta_hat': decision.delta_hat,
                'delta_detail': decision.delta_detail, 'reasoning': decision.reasoning, 'error': decision.error,
                'gaps': decision.gaps, 'recruitment': decision.recruitment,
                'actions': [{'op': a.op, 'role_id': a.role_id, 'source': a.source, 'gap_id': a.gap_id,
                             'reason': a.reason, 'description': a.role.description if a.role else None}
                            for a in decision.adjust_actions],
                'next_team': decision.next_team.ids if decision.next_team else None,
                'next_gap': decision.next_gap})
            trace.section(f'stop_adjust_round{n}', 'Stop/Adjust decision', decision.reasoning,
                          {'action': decision.action, 'forced': decision.forced, 'delta_hat': decision.delta_hat,
                           'delta_detail': decision.delta_detail, 'gaps': decision.gaps,
                           'next_team': decision.next_team.ids if decision.next_team else None,
                           'next_gap': decision.next_gap})
            print(f'Stop/Adjust after round {n}: {decision.reasoning}', flush=True)
            if decision.action != 'adjust':
                break
            team = decision.next_team

        # Native scoring of the frozen top-1 of the last scored round.
        final = next((r for r in reversed(rounds) if r.scored), None)
        top = final.top1 if final else None
        submission = {'system_level': top['system_level'], 'fault_type': top['fault_type']} if top else {}
        original_submission = dict(submission)
        adapter_audit = None
        if label_adapter != 'off' and final:
            tool_path = folder / f'round{final.round_num}_tool_results.json'
            observations = observations_from_tool_results(json.loads(tool_path.read_text()), str(tool_path))
            adapter_audit = adapt_labels(submission, observations, component=top['component'], profile=label_adapter)
            submission = adapter_audit['adapted']
            _dump(folder / 'label_adapter.json', adapter_audit)
            trace.section('label_adapter', 'Final label adaptation', None, adapter_audit)
            print(f'Label adapter ({label_adapter}): {original_submission} -> {submission}; '
                  f'status={adapter_audit["status"]}', flush=True)
        orch.session.end()
        if submission:
            backend = getattr(orch, 'action_backend', None)
            if backend is not None:
                backend.perform('submit', submission)
            else:
                problem.perform_action('submit', submission)
        orch.session.set_solution(submission)
        native = dict(problem.eval(submission, [], orch.session.get_duration()))
        extras = run_result.extra_results(native, truth=truth, rounds=rounds, decisions=decisions,
                                          usage=trace.usage, provider=provider, model=model,
                                          max_rounds=max_rounds)
        results = {**native, **extras, 'team_mode': team_mode, 'calibration': calibrate, 'stop_rule': stop_rule,
                   'shared_memory': memory is not None, 'recruit_targeted': False,
                   'share_evidence': share_evidence, 'epsilon': epsilon,
                   'reasoning_policy': {'mode': 'provider_default'}}
        if adapter_audit is not None:
            raw_sl, raw_ft = run_result.labels_correct(top, truth)
            results.update(submitted=submission, submitted_before_adapter=original_submission,
                           success_before_adapter=raw_sl and raw_ft,
                           system_level_correct_before_adapter=raw_sl,
                           fault_type_correct_before_adapter=raw_ft,
                           label_adapter=adapter_audit)
            results['metric_definitions'] = {**results['metric_definitions'],
                'success': 'AIOpsLab native eval of final labels after the explicitly enabled label adapter',
                'success_before_adapter': 'Raw frozen candidate labels before final label adaptation',
                'top_3_candidates': 'Unmodified diagnostic candidates before label adaptation'}

        # External confirmation → shared memory, once per incident.
        memory_record = None
        if final and truth['component']:
            confirmation = external_confirmation(final.workspace, truth)
            _dump(folder / 'external_confirmation.json', confirmation)
            teams = list(dict.fromkeys(role for r in rounds for role in r.team.ids))
        if final and truth['component'] and memory:
            memory_record = memory.record_round(
                incident_id, started_at=final.started_at, context=context, selected_roles=teams,
                services=collect_services(orch, namespace, memory, context, datetime.now(timezone.utc).isoformat()),
                workspace=final.workspace, ground_truth=truth)['round_id']
        results['memory_record'] = memory_record

        orch.session.set_results(results)
        orch.session.to_json()                   # native AIOpsLab session file (trace is empty)
        run_result.write_result_md(folder, results)
        print(f'\n{problem_id}: success={results.get("success")} rca_succ_stratus={results["rca_succ_stratus"]} '
              f'rounds={results["rounds"]} TTA={results.get("TTA", 0):.0f}s steps={results["steps"]} '
              f'tokens in/out/reasoning={results["in_tokens"]}/{results["out_tokens"]}/{results["reasoning_tokens"]}',
              flush=True)
        return results
    finally:
        client.chat.completions.create = original_create
        if orch.session and orch.session.problem:
            try:
                orch.session.problem.recover_fault()
            except Exception as exc:
                print(f'[warn] fault recovery failed: {type(exc).__name__}: {exc}', flush=True)
            finally:
                atexit.unregister(exit_cleanup_fault)
                orch.session.problem.app.cleanup()
        if hasattr(orch, 'prometheus'):
            orch.prometheus.teardown()


async def main(provider, problem_ids, max_rounds, memory_path, team_mode='dynamic', calibrate=True,
               stop_rule='delta', tau=TAU, use_memory=True, share_evidence=True,
               classification=None, output_root=None, condition=None, repeats=1, memory_snapshot=None, epsilon=EPSILON,
               label_adapter='off'):
    settings = dotenv_values(BASE_PARENT_DIR / '.env')
    prefix = provider.upper()
    api_key, base_url, model = (settings[f'{prefix}_{k}'] for k in ('API_KEY', 'BASE_URL', 'MODEL'))
    classification = classification or DEFAULT_CLASSIFICATION
    # Output layout: <output_root>/<condition>/<case_id>/repeat<N>/
    # condition defaults to a string encoding the active ablation flags so single runs are self-describing.
    if condition is None:
        parts = [team_mode]
        if not calibrate:
            parts.append('no_calibration')
        if stop_rule != 'delta':
            parts.append(f'stop_{stop_rule}')
        if not use_memory:
            parts.append('no_memory')
        if not share_evidence:
            parts.append('no_share_evidence')
        if label_adapter != 'off':
            parts.append(f'label_adapter_{label_adapter}')
        condition = '_'.join(parts)
    if output_root is None:
        output_root = RESULTS_DIR / 'diagnosis_runs' / classification
    output_root.mkdir(parents=True, exist_ok=True)

    # Memory isolation: when a snapshot is provided, each repeat gets its own isolated copy.
    # Without a snapshot, repeats share the same memory path (backward-compatible with single runs).
    if memory_snapshot:
        import shutil
        snapshot_src = Path(memory_snapshot)
        if not snapshot_src.is_dir():
            raise ValueError(f'Memory snapshot does not exist or is not a directory: {snapshot_src}')

    rows = []
    async with AsyncExitStack() as resources:
        retriever = SemanticMemoryRetriever.from_settings(
            settings, cache_dir=output_root / '_memory_rag_cache') if use_memory else None
        if retriever:
            resources.callback(retriever.close)
        client = await resources.enter_async_context(AsyncOpenAI(api_key=api_key, base_url=base_url, max_retries=1))
        for pid in problem_ids:
            for rep in range(1, repeats + 1):
                folder = output_root / condition / pid / f'repeat{rep}'

                # Isolate memory: copy snapshot to a temp directory unique to this (condition, pid, repeat).
                # The copy is read for history and written with new confirmed rounds; it does not pollute
                # the original snapshot or leak to other repeats.
                if use_memory:
                    if memory_snapshot:
                        temp_memory_path = folder / '_memory_isolated'
                        temp_memory_path.mkdir(parents=True, exist_ok=True)
                        # Copy snapshot contents into temp directory
                        for item in snapshot_src.iterdir():
                            dest = temp_memory_path / item.name
                            if item.is_dir():
                                shutil.copytree(item, dest, dirs_exist_ok=True)
                            else:
                                shutil.copy2(item, dest)
                        memory = SharedMemory(temp_memory_path, retriever=retriever)
                        pool_path = temp_memory_path / 'expert_pool.yaml'
                    else:
                        # No snapshot: use the shared memory path (backward-compatible single run).
                        memory = SharedMemory(memory_path or RESULTS_DIR / 'shared_memory', retriever=retriever)
                        pool_path = memory.path / 'expert_pool.yaml'
                else:
                    memory = None
                    pool_path = None

                rag_before = retriever.metadata() if retriever else {}
                try:
                    results = await run_problem(pid, client=client, provider=provider, model=model,
                                                max_rounds=max_rounds, memory=memory, pool_path=pool_path,
                                                folder=folder, team_mode=team_mode,
                                                calibrate=calibrate, stop_rule=stop_rule, tau=tau,
                                                share_evidence=share_evidence,
                                                classification=classification, epsilon=epsilon,
                                                label_adapter=label_adapter)
                    rows.append(run_result.batch_row(pid, results, repeat=rep, condition=condition))
                except Exception as exc:  # one broken problem must not stop the batch
                    print(f'{pid} rep{rep} FAILED: {type(exc).__name__}: {exc}', flush=True)
                    rows.append(run_result.batch_row(pid, error=f'{type(exc).__name__}: {exc}',
                                                     repeat=rep, condition=condition))
                finally:
                    if retriever:
                        metadata = retriever.metadata()
                        _dump(folder / 'memory_rag_usage.json', {
                            **metadata, **{key: metadata[key] - rag_before[key]
                                          for key in ('embedding_calls', 'embedding_texts', 'embedding_tokens')}})
    summary_root = output_root / condition
    summary = run_result.write_batch_summary(summary_root, rows, {'provider': provider, 'model': model,
                                                                  'reasoning_policy': {'mode': 'provider_default'},
                                                                  'max_rounds': max_rounds,
                                                                  'team_mode': team_mode,
                                                                  'calibration': calibrate,
                                                                  'stop_rule': stop_rule,
                                                                  'epsilon': epsilon,
                                                                  'tau': tau if stop_rule == 'threshold' else None,
                                                                  'shared_memory': use_memory,
                                                                  'memory_retrieval': retriever.metadata() if retriever else None,
                                                                  'recruit_targeted': False,
                                                                  'share_evidence': share_evidence,
                                                                  'classification': classification,
                                                                  'label_adapter': label_adapter,
                                                                  'condition': condition,
                                                                  'repeats': repeats,
                                                                  'memory_snapshot': str(memory_snapshot) if memory_snapshot else None})
    print(f'\nDone: {summary["completed"]}/{summary["problems"]} completed, '
          f'success_rate={summary["success_rate"]} → {summary_root}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--problem', help='one analysis problem ID')
    target.add_argument('--problems', help='comma-separated problem IDs, or "all"')
    parser.add_argument('--provider', choices=['qwen', 'deepseek'], default='qwen')
    parser.add_argument('--max-rounds', type=int, default=5, choices=range(1, 6), metavar='{1..5}')
    parser.add_argument('--memory-path', help='shared memory directory (ignored when --memory-snapshot is given)')
    parser.add_argument('--memory-snapshot',
                        help='read-only snapshot directory; each repeat gets an isolated copy so history reads '
                             'are consistent and writes do not leak across repeats. Without this, repeats share '
                             'the same --memory-path and later runs may see earlier confirmed rounds.')
    parser.add_argument('--team', choices=['dynamic', 'static'], default='dynamic',
                        help='dynamic: LLM picks the team and Stop/Adjust recruits/prunes (default); '
                             'static: all catalog experts every round, no adjustment')
    parser.add_argument('--no-calibration', dest='calibration', action='store_false',
                        help='skip independent evidence review and history-assisted calibration; the assessed confidence is final '
                             '(memory is still used for team selection, Stop/Adjust and recording)')
    parser.add_argument('--stop', dest='stop_rule', choices=STOP_RULES, default='delta',
                        help='delta: stop after two low-gain rounds with the same top-1 (default); '
                             'threshold: stop when top-1 confidence ≥ --tau')
    parser.add_argument('--epsilon', type=float, default=EPSILON,
                        help='marginal-gain threshold for delta stopping (0 collects all rounds up to the budget)')
    parser.add_argument('--tau', type=float, default=TAU,
                        help=f'top-1 confidence threshold for --stop threshold (default {TAU})')
    parser.add_argument('--share-evidence', dest='share_evidence', action='store_true', default=True,
                        help='share the previous round\'s evidence workspace with experts in the next round '
                             'to avoid redundant kubectl queries (default: enabled)')
    parser.add_argument('--no-share-evidence', dest='share_evidence', action='store_false',
                        help='disable evidence sharing; each round\'s experts query independently')
    parser.add_argument('--no-memory', dest='memory', action='store_false',
                        help='run without shared memory: no history for team selection, calibration or Δ̂ '
                             '(cold-start priors), no recorded incidents, no persisted expert pool')
    parser.add_argument('--classification', choices=['system_layer', 'fault_type', 'observability'],
                        default=DEFAULT_CLASSIFICATION,
                        help='expert classification scheme: system_layer (default), fault_type, or observability')
    parser.add_argument('--condition',
                        help='condition label written into the output path as <output_root>/<condition>/<case_id>/repeat<N>/; '
                             'defaults to a string encoding the active ablation flags (e.g. dynamic_no_calibration)')
    parser.add_argument('--label-adapter', choices=['off', 'core', 'compat'], default='off',
                        help='optional final label adapter; v2 core/compat use the same three evidence rules; preserves raw labels')
    parser.add_argument('--repeats', type=int, default=1, metavar='N',
                        help='run each problem N times; outputs go to repeat1/, repeat2/, … under the case directory (default 1)')
    parser.add_argument('--output-root', help='base directory for all outputs; defaults to data/results/diagnosis_runs/<classification>')
    args = parser.parse_args()
    if not args.memory and args.memory_path:
        parser.error('--memory-path cannot be used with --no-memory')
    if not args.memory and args.memory_snapshot:
        parser.error('--memory-snapshot cannot be used with --no-memory')
    if args.memory_snapshot and args.memory_path:
        parser.error('--memory-snapshot and --memory-path are mutually exclusive')
    if not 0 <= args.epsilon <= 1:
        parser.error('--epsilon must be between 0 and 1')
    if not 0 <= args.tau <= 1:
        parser.error('--tau must be between 0 and 1')
    if args.repeats < 1:
        parser.error('--repeats must be at least 1')
    ids = ([args.problem] if args.problem else
           sorted(GROUND_TRUTH) if args.problems == 'all' else args.problems.split(','))
    unknown = [p for p in ids if p not in GROUND_TRUTH]
    if unknown:
        parser.error(f'not an analysis problem with ground truth: {unknown}')
    output_root = Path(args.output_root) if args.output_root else None
    asyncio.run(main(args.provider, ids, args.max_rounds, args.memory_path, args.team, args.calibration,
                     args.stop_rule, args.tau, args.memory, args.share_evidence,
                     args.classification, output_root=output_root, condition=args.condition,
                     repeats=args.repeats, memory_snapshot=args.memory_snapshot, epsilon=args.epsilon,
                     label_adapter=args.label_adapter))
