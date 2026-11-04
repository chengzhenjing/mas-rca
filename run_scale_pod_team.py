"""Run six experts on the original scale-to-zero SocialNetwork case."""

import argparse
import asyncio
import atexit
import json
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from dotenv import dotenv_values
from openai import AsyncOpenAI

from aiopslab.multi_agent.diagnosis import ExpertAgent, diagnose_team
from aiopslab.multi_agent.experts import load_expert_pool
from aiopslab.multi_agent.evidence_workspace import build_workspace, assess_workspace
from aiopslab.multi_agent.shared_memory import SharedMemory, calibrate_workspace, external_confirmation
from aiopslab.multi_agent.service_metadata import collect_service_metadata
from aiopslab.orchestrator import Orchestrator
from aiopslab.orchestrator.orchestrator import exit_cleanup_fault
from aiopslab.paths import BASE_PARENT_DIR, RESULTS_DIR


async def main(provider='qwen', memory_path=None):
    settings = dotenv_values(BASE_PARENT_DIR / '.env')
    prefix = provider.upper()
    api_key = settings[f'{prefix}_API_KEY']
    base_url = settings[f'{prefix}_BASE_URL']
    model = settings[f'{prefix}_MODEL']
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    folder = RESULTS_DIR / 'scale_pod_zero_social_net_team_autonomous' / stamp
    folder.mkdir(parents=True, exist_ok=True)
    memory = SharedMemory(memory_path or RESULTS_DIR / 'shared_memory')

    def save(name, value):
        (folder / name).write_text(json.dumps(value, ensure_ascii=False, indent=2))

    save('model_config.json', {'provider': provider, 'base_url': base_url, 'model': model,
                               'initial_tool_choice': 'auto' if provider == 'deepseek' else 'required',
                               'final_tools_enabled': False})
    orch = Orchestrator()
    orch.register_agent(None, name='six-expert-team')
    calls = []
    agents = []
    results = {}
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
            raise RuntimeError('Scale-to-zero fault was not reproduced; model calls skipped.')

        # Retrieve by observable application context and the whole deployment inventory,
        # never by the experiment's hidden faulty_service or fault scenario name.
        diagnosis_started = datetime.now(timezone.utc).isoformat()
        context = {'application': 'social-network', 'namespace': namespace, 'symptom': '社交网络服务异常'}
        baseline = memory.latest_services(context={'application': context['application'], 'namespace': namespace},
                                          before=diagnosis_started)
        serialize = orch.kubectl.apps_v1_api.api_client.sanitize_for_serialization
        services = collect_service_metadata(
            serialize(orch.kubectl.apps_v1_api.list_namespaced_deployment(namespace).items),
            serialize(orch.kubectl.core_v1_api.list_namespaced_pod(namespace).items),
            serialize(orch.kubectl.core_v1_api.list_namespaced_service(namespace).items),
            previous=baseline['services'] if baseline else None,
            baseline_round_id=baseline['round_id'] if baseline else None,
        )
        round_id = 'scale-pod-team/' + stamp
        save('round_metadata.json', {'round_id': round_id, 'started_at': diagnosis_started,
                                    'context': context, 'services': services})
        experiences = memory.query(context=context, services=services, before=diagnosis_started)
        save('memory_retrieval.json', experiences)
        print(f'Round {round_id}; retrieved {len(experiences)} prior experiences.', flush=True)

        async with AsyncOpenAI(
            api_key=api_key, base_url=base_url, max_retries=1,
        ) as client:
            create = client.chat.completions.create

            async def record(**kwargs):
                # DeepSeek thinking mode accepts auto/none, but not required.
                if provider == 'deepseek' and kwargs.get('tool_choice') == 'required':
                    kwargs['tool_choice'] = 'auto'
                request = json.loads(json.dumps(kwargs['messages']))
                result = await create(**kwargs)
                calls.append({
                    'messages': request, 'model': result.model,
                    'tool_choice': kwargs.get('tool_choice'),
                    'tools_enabled': bool(kwargs.get('tools')),
                    'response': result.choices[0].message.model_dump(exclude_none=True),
                    'finish_reason': result.choices[0].finish_reason,
                    'usage': result.usage.model_dump() if result.usage else {},
                })
                save('model_calls.json', calls)
                print(f"Model response {len(calls)}: {request[0]['content'].splitlines()[0]}", flush=True)
                return result

            client.chat.completions.create = record
            print(f"Running six independent experts with {model}...", flush=True)
            agents = [ExpertAgent(role, client, model, namespace, started) for role in load_expert_pool().roles]
            task = (f'诊断命名空间 {namespace} 中的社交网络服务异常。'
                    f'本次实验部署于 {started.isoformat()} 开始，注意区分之前的历史事件。'
                    '请自行按职责取证，判断并输出一个或多个有证据依据的组件+故障层级+类型候选；各候选分别列出支持/反驳观测、可执行且能影响排序的缺口、原始置信度。组件用namespace/kind/name标识，缺口可用compare_with指定同一组件上的替代候选层级和类型。不输出诊断状态或可证伪观测字段。')
            team = await diagnose_team(agents, task, max_steps=8)
            results = {role: value for role, value in team.items() if not isinstance(value, BaseException)}
            save('errors.json', {role: {'type': type(value).__name__, 'message': str(value)}
                                 for role, value in team.items() if isinstance(value, BaseException)})

        scope = {'namespace': namespace, 'started_at': started.isoformat()}
        output = {role: {'scope': scope, 'candidates': [{
            'root_cause': result.root_cause,
            'evidence': list(result.evidence),
            'evidence_gaps': list(result.evidence_gaps),
            'raw_confidence': result.raw_confidence,
        } for result in candidates]} for role, candidates in results.items()}
        save('results.json', output)
        expert_outputs = {role: output[role] if role in output else {'scope': scope, 'candidates': [],
                          'error': {'type': type(value).__name__, 'message': str(value)}}
                          for role, value in team.items()}
        save('expert_outputs.json', expert_outputs)
        workspace = build_workspace(expert_outputs)
        save('evidence_workspace_initial.json', workspace)
        print(f"Workspace: {len(workspace['candidates'])} merged candidates; assessing shared evidence...", flush=True)
        async with AsyncOpenAI(api_key=api_key, base_url=base_url, max_retries=0) as assessor:
            async def assess(messages, name='workspace_assessment'):
                call = {'requested_model': model, 'messages': messages}
                save(name + '_call.json', call)
                response = await assessor.chat.completions.create(
                    model=model, messages=messages, response_format={'type': 'json_object'},
                    temperature=0.2, max_tokens=8192, timeout=600,
                )
                call.update(model=response.model, response=response.choices[0].message.model_dump(exclude_none=True),
                            finish_reason=response.choices[0].finish_reason,
                            usage=response.usage.model_dump() if response.usage else {})
                save(name + '_call.json', call)
                return response.choices[0].message.content

            try:
                workspace = await assess_workspace(expert_outputs, assess)
            except Exception as exc:
                workspace['assessment_error'] = {'type': type(exc).__name__, 'message': str(exc)}
                save('workspace_assessment_error.json', workspace['assessment_error'])
            save('evidence_workspace_before_calibration.json', workspace)
            print('Shared evidence assessment finished; applying memory if available...', flush=True)
            if not workspace.get('assessment_error') and workspace['candidates']:
                async def calibrate(messages):
                    return await assess(messages, 'memory_calibration')

                try:
                    workspace = await calibrate_workspace(workspace, round_id=round_id, started_at=diagnosis_started,
                                                          context=context, services=services,
                                                          experiences=experiences, llm_call=calibrate)
                except Exception as exc:
                    workspace['calibration_error'] = {'type': type(exc).__name__, 'message': str(exc)}
                    save('memory_calibration_error.json', workspace['calibration_error'])
        save('evidence_workspace.json', workspace)
        if workspace['candidates'] and not workspace.get('assessment_error') and not workspace.get('calibration_error'):
            # Only the external confirmation step receives this round's hidden truth.
            ground_truth = {'component': {'namespace': namespace, 'kind': 'Deployment', 'name': service},
                            'system_level': 'Virtualization', 'fault_type': 'Operation Error'}
            confirmation = external_confirmation(workspace, ground_truth)
            save('external_confirmation.json', confirmation)
            record = memory.record_round(round_id, started_at=diagnosis_started, context=context,
                                         selected_roles=[agent.role.id for agent in agents], services=services,
                                         workspace=workspace, ground_truth=ground_truth)
            save('shared_memory_record.json', record)
            print('External confirmation:', confirmation['correct'], flush=True)
        print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)
        print('Results:', folder, flush=True)
    finally:
        save('model_calls.json', calls)
        save('tool_results.json', {agent.role.id: agent.tool_results for agent in agents})
        save('gap_checks.json', {agent.role.id: agent.gap_checks for agent in agents})
        if results:
            save('evidence.json', {role: [
                {'root_cause': candidate.root_cause, 'evidence': list(candidate.evidence)}
                for candidate in candidates] for role, candidates in results.items()})
        if orch.session and orch.session.problem:
            orch.session.problem.recover_fault()
            atexit.unregister(exit_cleanup_fault)
            orch.session.problem.app.cleanup()
        if hasattr(orch, 'prometheus'):
            orch.prometheus.teardown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provider', choices=['qwen', 'deepseek'], default='qwen')
    parser.add_argument('--memory-path', help='Markdown memory directory (default: results/shared_memory)')
    args = parser.parse_args()
    asyncio.run(main(args.provider, args.memory_path))
