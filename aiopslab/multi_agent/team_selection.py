"""Pick the initial diagnosis team from the expert pool with one LLM call.

The LLM sees the incident context, a compact service summary and the teams used in
similar confirmed incidents (SharedMemory), and returns a subset of pool role IDs.
"""

import json

from .experts import ExpertPool, TeamConfig

MIN_ROLES = 2


def _service_summary(services: dict) -> list[dict]:
    """Names, presence and changed fields only; full snapshots are too large for the prompt."""
    result = []
    for name, data in services.items():
        changes = data.get('change_set')
        result.append({'service': name, 'present': data.get('present', True),
                       'changed_fields': None if changes is None else [c['field'] for c in changes][:10]})
    return result


def _history_summary(experiences: list[dict]) -> list[dict]:
    return [{'round_id': r['round_id'], 'context': r['context'], 'selected_roles': r['selected_roles'],
             'effective_roles': r.get('effective_roles'),
             'ground_truth': {k: r['ground_truth'][k] for k in ('component', 'system_level', 'fault_type')}}
            for r in experiences]


def _validate_selection(data, pool: ExpertPool, min_roles: int, max_roles: int) -> list[dict]:
    if not isinstance(data, dict) or set(data) != {'roles'} or not isinstance(data['roles'], list):
        raise ValueError('Team selection requires only a roles array')
    picked, seen = [], set()
    for item in data['roles']:
        if not isinstance(item, dict) or set(item) != {'role_id', 'reason'}:
            raise ValueError('Each selected role needs role_id and reason')
        rid = item['role_id']
        if not isinstance(rid, str) or rid not in pool or pool.get_role(rid).kind != 'domain' or rid in seen:
            raise ValueError(f'Selected role must be a unique pool role ID: {rid!r}')
        if not isinstance(item['reason'], str) or not item['reason'].strip():
            raise ValueError('Each selected role needs a reason')
        seen.add(rid)
        picked.append(item)
    if not min_roles <= len(picked) <= max_roles:
        raise ValueError(f'Select between {min_roles} and {max_roles} roles, got {len(picked)}')
    return picked


async def select_initial_team(pool: ExpertPool, *, context: dict, services: dict, experiences: list[dict],
                              llm_call, min_roles: int = MIN_ROLES,
                              max_roles: int | None = None) -> tuple[TeamConfig, dict]:
    """Return (team, audit). Raises ValueError on malformed output; the caller decides the fallback."""
    pool = ExpertPool(pool.classification, tuple(r for r in pool.roles if r.kind == 'domain'))
    max_roles = max_roles or len(pool.roles)
    min_roles = min(min_roles, len(pool.roles))
    payload = {
        'context': context,
        'services': _service_summary(services),
        'expert_pool': [{'role_id': r.id, 'kind': r.kind, 'description': r.description} for r in pool.roles],
        'similar_history': _history_summary(experiences),
    }
    messages = [{'role': 'system', 'content':
        '你是故障诊断团队的组建者。根据故障现象、服务变更摘要和相似历史事故，从专家池中挑选本轮参与并行诊断的角色。'
        f'选择 {min_roles} 到 {max_roles} 个角色，只用专家池中已有的 role_id，不新增角色。'
        '优先覆盖与现象最相关的层级；历史经验中 effective_roles 是对已确认根因提供了支持证据的角色，selected_roles 是当时参与的全部角色。'
        '历史根因只代表过去，不能当成本轮事实；相同服务名不等于相同故障，不要只因历史出现过就选择。'
        '只选择已有的领域专家，禁止生成或选择定向专家。'
        '无关领域的角色不选，以节省调用；不确定时保留能区分主要竞争假设的角色。'
        '只返回 JSON：{"roles":[{"role_id":"专家池中的ID","reason":"简短理由"}]}'},
        {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]
    picked = _validate_selection(json.loads(await llm_call(messages)), pool, min_roles, max_roles)
    team = TeamConfig.from_roles(pool.get_role(item['role_id']) for item in picked)
    return team, {'method': 'llm', 'roles': picked,
                  'memory_round_ids': [r['round_id'] for r in experiences]}
