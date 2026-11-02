#!/usr/bin/env python3
"""Run one original AIOpsLab analysis task with a configured model provider."""

import argparse
import asyncio
import json
import time

from dotenv import dotenv_values

from aiopslab.orchestrator import Orchestrator
from aiopslab.paths import BASE_PARENT_DIR, RESULTS_DIR, config
from clients.generic_openai import GenericOpenAIAgent


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provider', choices=['deepseek', 'qwen'], default='deepseek')
    parser.add_argument('--problem', default='k8s_target_port-misconfig-analysis-1')
    parser.add_argument('--max-steps', type=int, default=15)
    parser.add_argument('--results-subdir', help='Directory name under aiopslab/data/results.')
    args = parser.parse_args()
    if '-analysis-' not in args.problem:
        parser.error('Choose an analysis problem ID.')
    if args.max_steps < 1:
        parser.error('--max-steps must be positive.')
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
    results_dir = RESULTS_DIR / (args.results_subdir or (
        'deepseek_flash_analysis' if args.provider == 'deepseek' else 'qwen38_flash_analysis'
    ))
    orch = Orchestrator(results_dir=results_dir)
    orch.register_agent(agent, name=f'{model}-original-generic-agent')
    print(f'Model: {model}; problem: {args.problem}; max steps: {args.max_steps}; cache: disabled', flush=True)
    error = None
    try:
        description, instructions, apis = orch.init_problem(args.problem)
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
            'max_steps': args.max_steps,
            'cache_enabled': False,
            'model_calls': len(calls),
            'calls': calls,
            'solution': session.solution if session else None,
            'results': session.results if session else {},
            'error': error,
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
