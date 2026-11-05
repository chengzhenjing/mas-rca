"""Result recording compatible with AIOpsLab's native format, plus additional fields.

Matches the shape of session.to_json() so batch analysis scripts can handle both.
"""

import json
from pathlib import Path


def save_run_result(
    folder: Path,
    provider: str,
    model: str,
    max_rounds: int,
    ground_truth: dict,
    result1,
    result2,
    decision,
    trace,
):
    """Save run_summary.json with native + extra fields."""
    # Per-round summaries
    def round_summary(result):
        top1 = result.top1
        return {
            'team': result.team.ids,
            'confirmed': result.confirmed,
            'top1': {
                'component': top1['component'] if top1 else None,
                'system_level': top1.get('system_level') if top1 else None,
                'fault_type': top1.get('fault_type') if top1 else None,
                'confidence': top1.get('confidence') if top1 else None,
            } if top1 else None,
            'system_level_correct': top1.get('system_level') == ground_truth['system_level'] if top1 else False,
            'fault_type_correct': top1.get('fault_type') == ground_truth['fault_type'] if top1 else False,
            'open_gaps': len(result.remaining_gaps),
            'failed_roles': result.failed_roles,
        }

    # Token accounting from trace.usage
    per_stage = {}
    for rec in trace.usage:
        stage = rec['stage']
        if stage not in per_stage:
            per_stage[stage] = {'prompt_tokens': 0, 'completion_tokens': 0, 'reasoning_tokens': 0, 'calls': 0}
        per_stage[stage]['prompt_tokens'] += rec['prompt_tokens']
        per_stage[stage]['completion_tokens'] += rec['completion_tokens']
        per_stage[stage]['reasoning_tokens'] += rec['reasoning_tokens']
        per_stage[stage]['calls'] += 1

    total_prompt = sum(rec['prompt_tokens'] for rec in trace.usage)
    total_completion = sum(rec['completion_tokens'] for rec in trace.usage)
    total_reasoning = sum(rec['reasoning_tokens'] for rec in trace.usage)

    # Build summary
    summary = {
        'provider': provider,
        'model': model,
        'max_rounds': max_rounds,
        'rounds_completed': 2 if result2 else 1,
        'ground_truth': ground_truth,
        'final_correct': result2.confirmed if result2 else result1.confirmed,
        'round1': round_summary(result1),
        'token_usage': {
            'total_prompt_tokens': total_prompt,
            'total_completion_tokens': total_completion,
            'total_reasoning_tokens': total_reasoning,
            'total_tokens': total_prompt + total_completion,
            'per_stage': per_stage,
        },
        'steps': len(trace.usage),  # Total LLM calls
    }

    if result2:
        summary['round2'] = round_summary(result2)
        summary['stop_adjust'] = {
            'action': decision.action,
            'delta_hat': decision.delta_hat,
            'team_added': [a.role_id for a in decision.adjust_actions if a.op == 'add'],
            'team_removed': [a.role_id for a in decision.adjust_actions if a.op == 'remove'],
        }

    # AIOpsLab-compatible fields
    summary['success'] = summary['final_correct']
    summary['in_tokens'] = total_prompt
    summary['out_tokens'] = total_completion

    (folder / 'run_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary
