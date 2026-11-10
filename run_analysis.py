#!/usr/bin/env python3
"""Run one original AIOpsLab analysis task with a configured model provider."""

import argparse
import asyncio
import json
import time
import atexit

from dotenv import dotenv_values

from aiopslab.orchestrator import Orchestrator
from aiopslab.paths import BASE_PARENT_DIR, RESULTS_DIR, config
from clients.generic_openai import GenericOpenAIAgent


def validate_injected_fault(orch, problem_id):
    """Collect independent evidence, outside the model's context."""
    namespace = orch.session.problem.namespace
    core = orch.kubectl.core_v1_api
    if problem_id.startswith('scale_pod_zero_'):
        deployment = orch.kubectl.get_deployment('user-service', namespace)
        return {'valid': deployment.spec.replicas == 0,
                'desired_replicas': deployment.spec.replicas,
                'available_replicas': deployment.status.available_replicas}
    if problem_id.startswith('assign_to_non_existent_node_'):
        deployment = orch.kubectl.get_deployment('user-service', namespace)
        selector = deployment.spec.template.spec.node_selector or {}
        nodes = [node.metadata.name for node in core.list_node().items]
        target = selector.get('kubernetes.io/hostname')
        return {'valid': bool(target) and target not in nodes,
                'node_selector': selector, 'existing_nodes': nodes}
    if problem_id == 'redeploy_without_PV-analysis-1':
        deadline = time.monotonic() + 60
        while True:
            claims = core.list_namespaced_persistent_volume_claim(namespace).items
            pods = core.list_namespaced_pod(namespace).items
            pending = [claim.metadata.name for claim in claims if claim.status.phase == 'Pending']
            bound = bool(claims) and all(claim.status.phase == 'Bound' for claim in claims)
            ready = bool(pods) and all(orch.kubectl._pod_is_ready_or_succeeded(pod) for pod in pods)
            if (bound and ready) or time.monotonic() >= deadline:
                events = core.list_namespaced_event(namespace).items
                return {
                    'valid': bool(pending),
                    'pending_pvcs': pending,
                    'pvc_phases': {claim.metadata.name: claim.status.phase for claim in claims},
                    'all_pods_ready': ready,
                    'events': [{'reason': event.reason, 'message': event.message} for event in events],
                    'note': 'Original storage fault requires persistent PVC binding failure; healthy redeployment is not a valid RCA trial.',
                }
            time.sleep(5)
    return None


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provider', choices=['deepseek', 'qwen'], default='deepseek')
    parser.add_argument('--problem', default='k8s_target_port-misconfig-analysis-1')
    parser.add_argument('--max-steps', type=int, default=15)
    parser.add_argument('--condition', default='single_agent',
                        help='condition label written into the output path (default: single_agent)')
    parser.add_argument('--repeat', type=int, default=1, metavar='N',
                        help='repeat index for this run, used as the repeat<N> directory name (default: 1)')
    parser.add_argument('--output-root',
                        help='base directory; outputs go to <output_root>/<condition>/<case_id>/repeat<N>/; '
                             'defaults to data/results/single_agent_runs')
    args = parser.parse_args()
    if '-analysis-' not in args.problem:
        parser.error('Choose an analysis problem ID.')
    if args.max_steps < 1:
        parser.error('--max-steps must be positive.')
    if args.repeat < 1:
        parser.error('--repeat must be at least 1.')
    if config.get('k8s_host') != 'kind':
        parser.error('This local runner expects the configured kind debugging environment.')

    settings = dotenv_values(BASE_PARENT_DIR / '.env')
    prefix = args.provider.upper()
    api_key = settings.get(f'{prefix}_API_KEY')
    model = settings.get(f'{prefix}_MODEL')
    base_url = settings.get(f'{prefix}_BASE_URL')
    if not api_key:
        parser.error(f'Set {prefix}_API_KEY in the ignored .env file.')
    if not model or not base_url:
        parser.error(f'Set {prefix}_MODEL and {prefix}_BASE_URL in the ignored .env file.')

    from pathlib import Path
    output_root = Path(args.output_root) if args.output_root else RESULTS_DIR / 'single_agent_runs'
    results_dir = output_root / args.condition / args.problem / f'repeat{args.repeat}'

    agent = GenericOpenAIAgent(base_url=base_url, model=model, api_key=api_key)
    agent.llm.cache = None
    agent.llm.max_tokens = 4096
    agent.llm.client = agent.llm.client.with_options(max_retries=1)
    calls = []
    first_request = {}
    create_completion = agent.llm.client.chat.completions.create

    def record_completion(**kwargs):
        if not first_request:
            first_request.update({
                'messages': json.loads(json.dumps(kwargs['messages'])),
                'generation_settings': {
                    key: value for key, value in kwargs.items() if key != 'messages'
                },
            })
        started = time.monotonic()
        response = create_completion(**kwargs)
        calls.append({
            'model': response.model,
            'seconds': time.monotonic() - started,
            'finish_reason': response.choices[0].finish_reason,
            'usage': response.usage.model_dump() if response.usage else {},
        })
        return response

    agent.llm.client.chat.completions.create = record_completion
    orch = Orchestrator(results_dir=results_dir)
    orch.register_agent(agent, name=f'{model}-original-generic-agent')
    print(f'Model: {model}; problem: {args.problem}; max steps: {args.max_steps}; cache: disabled', flush=True)
    error = None
    fault_validation = None
    try:
        description, instructions, apis = orch.init_problem(args.problem)
        fault_validation = validate_injected_fault(orch, args.problem)
        if fault_validation is not None:
            results_dir.mkdir(parents=True, exist_ok=True)
            validation_path = results_dir / f'{orch.session.session_id}_fault_validation.json'
            validation_path.write_text(json.dumps(fault_validation, indent=2))
            if not fault_validation['valid']:
                from aiopslab.orchestrator.orchestrator import exit_cleanup_fault
                print('Fault not reproduced; no model call or accuracy score will be made.', flush=True)
                orch.session.problem.app.cleanup()
                orch.prometheus.teardown()
                atexit.unregister(exit_cleanup_fault)
                raise RuntimeError('FaultNotReproduced: the original injector did not create the expected fault in this environment')
        agent.init_context(description, instructions, apis)
        await orch.start_problem(max_steps=args.max_steps)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'.replace(api_key, '[REDACTED]')
        print(error, flush=True)
    finally:
        results_dir.mkdir(parents=True, exist_ok=True)
        session = orch.session
        session_id = str(session.session_id) if session else 'initialization-failed'
        metadata = {
            'provider': args.provider,
            'requested_model': model,
            'base_url': base_url,
            'problem_id': args.problem,
            'condition': args.condition,
            'repeat': args.repeat,
            'max_steps': args.max_steps,
            'cache_enabled': False,
            'model_calls': len(calls),
            'calls': calls,
            'solution': session.solution if session else None,
            'results': session.results if session else {},
            'error': error,
            'fault_validation': fault_validation,
        }
        if first_request:
            request_path = results_dir / f'{session_id}_initial_request.json'
            request_path.write_text(json.dumps(first_request, indent=2, ensure_ascii=False))
            metadata['initial_request_file'] = str(request_path)
        metadata_path = results_dir / f'{session_id}_run_metadata.json'
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
        print('Final solution:', metadata['solution'], flush=True)
        print('Final results:', metadata['results'], flush=True)
        print('Run metadata:', metadata_path, flush=True)
        agent.llm.client.close()
    return 0 if error is None and metadata['results'].get('success') else 1


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))
