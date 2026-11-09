import json

from aiopslab.multi_agent import run_result
from aiopslab.multi_agent.experts import TeamConfig, load_expert_pool
from aiopslab.multi_agent.stop_adjust import StopAdjustDecision


def test_markdown_and_batch_keep_api_and_expert_validation_failures_separate(tmp_path):
    folder = tmp_path / 'example-analysis-1'
    folder.mkdir()
    truth = {'component': {'namespace': 'ns', 'kind': 'Deployment', 'name': 'db'},
             'system_level': 'Application', 'fault_type': 'Authentication Issue'}
    workspace = {
        'candidates': {'c1': {**truth, 'id': 'c1', 'confidence': 0.72}},
        'evidence': {'e1': {'kind': 'observed', 'id': 'e1', 'source_ref': {'kind': 'log_record'},
                            'value': 'denied | code 13\n<details>', 'reports': []}},
    }
    (folder / 'round1_workspace_final.json').write_text(json.dumps(workspace), encoding='utf-8')
    result = run_result.RoundResult(
        round_num=1, team=TeamConfig.default(load_expert_pool()), workspace=workspace,
        errors={'app_service': {'stage': 'output_validation'},
                'db_middleware': {'stage': 'output_validation'},
                'network_mesh': {'stage': 'execution'}},
    )
    decision = StopAdjustDecision('stop', delta_hat=0.03, reasoning='Δ̂=0.030 < ε=0.050')
    call = {'stage': 'round1', 'seconds': 1, 'prompt_tokens': 0, 'completion_tokens': 0, 'reasoning_tokens': 0}
    native = {'success': True, 'system_level_correct': True, 'fault_type_correct': True, 'TTA': 1.0}
    results = {**native, **run_result.extra_results(
        native, truth=truth, rounds=[result], decisions=[decision], usage=[
            {**call, 'error': True}, {**call, 'error': False},
        ], provider='qwen', model='test', max_rounds=5)}
    run_result.write_result_md(folder, results)
    summary = run_result.write_batch_summary(tmp_path, [
        run_result.batch_row(folder.name, results),
        run_result.batch_row('initialization-failed', error='Deployment error'),
    ], {'model': 'test'})

    assert results['failed_llm_calls'] == results['per_round'][0]['failed_llm_calls'] == 1
    assert results['expert_output_validation_failures'] == results['per_round'][0]['expert_output_validation_failures'] == 2
    assert summary['total_llm_calls'] == 2
    assert summary['total_failed_llm_calls'] == 1
    assert summary['total_expert_output_validation_failures'] == 2
    assert summary['rows'][1]['expert_output_validation_failures'] is None
    for path in (folder / 'result.md', tmp_path / 'batch_summary.md'):
        text = path.read_text(encoding='utf-8')
        assert text.startswith('# ')
        assert '| 模型 API 失败数 | 1 |' in text
        assert '| 专家输出校验失败数 | 2 |' in text
    report = (folder / 'result.md').read_text(encoding='utf-8')
    assert 'denied &#124; code 13 &lt;details&gt;' in report
    assert 'Deployment/db · Application + Authentication Issue' in report
    assert '[完整运行轨迹](trace/index.md)' in report


def test_batch_marks_missing_historical_validation_count_as_unknown(tmp_path):
    row = run_result.batch_row('old-case', {'llm_calls': 3, 'failed_llm_calls': 0})
    summary = run_result.write_batch_summary(tmp_path, [row], {'model': 'test'})
    assert summary['total_failed_llm_calls'] == 0
    assert summary['total_expert_output_validation_failures'] is None
    assert '| 专家输出校验失败数 | — |' in (tmp_path / 'batch_summary.md').read_text(encoding='utf-8')
