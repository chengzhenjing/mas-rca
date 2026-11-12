"""Markdown trace of one run: every LLM call in full, plus a structured summary per stage.

Layout under <run folder>/trace/:
  index.md                  timeline of all stages and LLM calls (time, latency, tokens, file)
  <stage>.md                one file per stage, e.g. round1_expert_app_service.md,
                            round1_workspace_assessment.md, round1_stop_adjust.md

Expert conversations re-send the whole history on every call, so for those only the
messages that are new since the previous call are written.
"""

from __future__ import annotations

import json
import re
import time
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path

MAX_MESSAGE_CHARS = 12000   # longer tool outputs are cut; full data stays in round*_tool_results.json

current_stage: ContextVar[str] = ContextVar('trace_stage', default='run')
_EXPERT = re.compile(r'你是故障诊断团队中的 (\S+) 专家')


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _fence(text: str, lang: str = '') -> str:
    text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False, indent=2, default=str)
    if not lang:
        try:
            text = json.dumps(json.loads(text), ensure_ascii=False, indent=2)
            lang = 'json'
        except (TypeError, ValueError):
            pass
    if len(text) > MAX_MESSAGE_CHARS:
        text = text[:MAX_MESSAGE_CHARS] + f'\n… [截断，原长 {len(text)} 字符]'
    ticks = '````' if '```' in text else '```'
    return f'{ticks}{lang}\n{text}\n{ticks}\n'


def _json(value) -> str:
    return _fence(json.dumps(value, ensure_ascii=False, indent=2, default=str), 'json')


class Trace:
    def __init__(self, folder: Path):
        self.dir = Path(folder) / 'trace'
        self.dir.mkdir(parents=True, exist_ok=True)
        self._seen: dict[str, int] = {}     # stage -> messages already written
        self._calls: dict[str, int] = {}
        self.usage: list[dict] = []         # one record per LLM call, for token accounting
        self._index = self.dir / 'index.md'
        self._index.write_text('# Run trace index\n\n| 时间 (UTC) | 阶段 | 事件 | 耗时 s | 输入/输出/推理 tokens | 文件 |\n'
                               '|---|---|---|---|---|---|\n', encoding='utf-8')

    # ------------------------------------------------------------------ files
    def _append(self, stage: str, text: str):
        path = self.dir / f'{stage}.md'
        if not path.exists():
            text = f'# {stage}\n\n' + text
        with path.open('a', encoding='utf-8') as handle:
            handle.write(text + '\n')

    def _row(self, stage: str, event: str, seconds=None, usage=None):
        tokens = ''
        if usage:
            reasoning = (usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
            tokens = f"{usage.get('prompt_tokens')}/{usage.get('completion_tokens')}/{reasoning}"
        secs = '' if seconds is None else f'{seconds:.1f}'
        with self._index.open('a', encoding='utf-8') as handle:
            handle.write(f'| {_now()} | {stage} | {event} | {secs} | {tokens} | [{stage}.md]({stage}.md) |\n')

    # ------------------------------------------------------------------ stages
    def section(self, stage: str, title: str, body: str | None = None, metadata: dict | None = None):
        """Structured stage summary: markdown prose + optional metadata as description list.

        metadata: flat dict of key-value pairs rendered as "**Key**: value" lines.
                  Lists are joined with commas; nested dicts remain JSON.
        """
        text = f'## {title}\n\n_{_now()}_\n\n'
        if body:
            text += body.rstrip() + '\n\n'
        if metadata:
            text += self._render_metadata(metadata) + '\n'
        self._append(stage, text)
        self._row(stage, title)

    @staticmethod
    def _render_metadata(data: dict) -> str:
        """Render flat metadata as markdown description list; nest complex values as JSON."""
        lines = []
        for k, v in data.items():
            key = k.replace('_', ' ').title()
            if v is None:
                val = '(无)'
            elif isinstance(v, bool):
                val = '✓' if v else '✗'
            elif isinstance(v, (int, float)):
                val = str(v)
            elif isinstance(v, str):
                val = v
            elif isinstance(v, list):
                if not v:
                    val = '(空)'
                elif all(isinstance(x, str) for x in v):
                    val = ', '.join(v)
                else:
                    val = '\n' + _fence(json.dumps(v, ensure_ascii=False, indent=2), 'json')
            elif isinstance(v, dict):
                val = '\n' + _fence(json.dumps(v, ensure_ascii=False, indent=2), 'json')
            else:
                val = str(v)
            lines.append(f'**{key}**: {val}')
        return '\n'.join(lines) + '\n'

    # ------------------------------------------------------------------ LLM calls
    def wrap_client(self, client, provider: str | None = None):
        """Route every chat.completions.create through the trace. Returns the original method."""
        original = client.chat.completions.create

        async def traced(**kwargs):
            if provider == 'deepseek' and kwargs.get('tool_choice') == 'required':
                kwargs['tool_choice'] = 'auto'
            messages = kwargs.get('messages', [])
            stage = current_stage.get()
            match = _EXPERT.search(messages[0].get('content', '') if messages else '')
            if match:
                stage = f'{stage}_expert_{match.group(1)}'
            start = time.monotonic()
            try:
                result = await original(**kwargs)
            except Exception as exc:
                self._log_call(stage, kwargs, messages, None, time.monotonic() - start, exc, bool(match))
                raise
            self._log_call(stage, kwargs, messages, result, time.monotonic() - start, None, bool(match))
            return result

        client.chat.completions.create = traced
        return original

    def _log_call(self, stage, kwargs, messages, result, seconds, error, conversation):
        n = self._calls[stage] = self._calls.get(stage, 0) + 1
        # Only expert conversations grow call by call; other stages send fresh messages each time.
        seen = self._seen.get(stage, 0) if conversation else 0
        if seen > len(messages):
            seen = 0
        new = messages[seen:]
        params = {k: kwargs[k] for k in ('model', 'temperature', 'max_tokens', 'max_completion_tokens', 'extra_body', 'tool_choice') if k in kwargs}
        params['tools'] = [t['function']['name'] for t in kwargs.get('tools') or []]
        text = f'## LLM call {n}\n\n_{_now()} · {seconds:.1f}s · {json.dumps(params, ensure_ascii=False)}_\n\n'
        if seen:
            text += f'_前 {seen} 条消息见上一次调用，以下只列新增消息。_\n\n'
        for i, msg in enumerate(new, seen + 1):
            label = msg.get('role', '?')
            if msg.get('tool_call_id'):
                label += f" (tool_call_id={msg['tool_call_id']})"
            text += f'### 输入 [{i}] {label}\n\n'
            if msg.get('content'):
                text += _fence(msg['content'])
            for call in msg.get('tool_calls') or []:
                fn = call.get('function', {})
                text += f"工具调用 `{fn.get('name')}`：\n\n" + _fence(fn.get('arguments', ''))
        usage = None
        if error is not None:
            text += f'### 错误\n\n{type(error).__name__}: {error}\n'
        else:
            choice = result.choices[0]
            message = choice.message.model_dump(exclude_none=True)
            usage = result.usage.model_dump() if result.usage else {}
            text += f'### 输出 (finish_reason={choice.finish_reason})\n\n'
            if message.get('reasoning_content'):
                text += '<details><summary>推理过程 ' f"({len(message['reasoning_content'])} 字符)</summary>\n\n" \
                        + _fence(message['reasoning_content'], 'text') + '\n</details>\n\n'
            if message.get('content'):
                text += _fence(message['content'])
            for call in message.get('tool_calls') or []:
                fn = call.get('function', {})
                text += f"工具调用 `{fn.get('name')}`：\n\n" + _fence(fn.get('arguments', ''))
            text += f'用量：`{json.dumps(usage, ensure_ascii=False)}`\n'
            # The assistant reply becomes the next call's history; count it as written.
            self._seen[stage] = len(messages) + 1
        self._append(stage, text)
        self._row(stage, f'LLM call {n}' + (' ✗' if error else ''), seconds, usage)
        self.usage.append({'stage': stage, 'seconds': seconds, 'error': error is not None,
                           'generation_options': {k: params[k] for k in
                                                  ('max_tokens', 'max_completion_tokens', 'extra_body') if k in params},
                           'prompt_tokens': (usage or {}).get('prompt_tokens') or 0,
                           'completion_tokens': (usage or {}).get('completion_tokens') or 0,
                           'reasoning_tokens': ((usage or {}).get('completion_tokens_details') or {})
                                               .get('reasoning_tokens') or 0})


# ---------------------------------------------------------------------- stage renderers

def _label(c: dict) -> str:
    comp = c['component']
    return f"{comp['kind']}/{comp['name']} · {c['system_level']} + {c['fault_type']}"


def candidates_table(workspace: dict, before: dict | None = None) -> str:
    """Markdown table of candidates sorted by confidence; with `before`, shows the change."""
    cands = sorted(workspace.get('candidates', {}).values(), key=lambda c: (-(c.get('confidence') or 0), c['id']))
    head = '| # | 候选 | ' + ('之前 | ' if before else '') + '置信度 | 支持/反驳证据 | 开放缺口 | 理由 |\n'
    head += '|---|---|' + ('---|' if before else '') + '---|---|---|---|\n'
    rows = []
    for i, c in enumerate(cands, 1):
        a = c.get('assessment') or {}
        reason = (c.get('calibration') or {}).get('reason') if before else a.get('reason')
        prev = ''
        if before:
            p = (before.get('candidates', {}).get(c['id']) or {}).get('confidence')
            prev = f"{p if p is not None else '—'} | "
        rows.append(f"| {i} | {_label(c)} | {prev}{c.get('confidence')} | "
                    f"{len(a.get('supporting_evidence_ids', []))}/{len(a.get('contradicting_evidence_ids', []))} | "
                    f"{len(c.get('gap_ids', []))} | {(reason or '').replace('|', '/')[:160]} |")
    return head + '\n'.join(rows) + '\n'


def gaps_list(workspace: dict) -> str:
    names = {cid: _label(c) for cid, c in workspace.get('candidates', {}).items()}
    lines = []
    for g in workspace.get('gaps', []):
        cmp = g.get('compare_with')
        ben = g.get('beneficiary') or {}
        lines.append(f"- [{names.get(g['candidate_id'], g['candidate_id'])}] {g['missing_observation']}\n"
                     f"  - 查询：`{g.get('tool', 'kubectl_read')} {' '.join(g.get('args', []))}`"
                     + (f"；对比 {cmp['system_level']}+{cmp['fault_type']}" if cmp else '')
                     + (f"；受益 {ben.get('candidate')}/{ben.get('direction')}" if ben else ''))
    closed = workspace.get('closed_gaps', [])
    by = {}
    for g in closed:
        by[g.get('closed_by') or 'build_workspace'] = by.get(g.get('closed_by') or 'build_workspace', 0) + 1
    return (f"开放缺口 {len(workspace.get('gaps', []))} 个；已关闭 {len(closed)} 个 {by}\n\n" + '\n'.join(lines) + '\n')


def expert_output_summary(output: dict) -> str:
    if output.get('error'):
        return f"**失败**：{output['error']['type']}: {output['error']['message']}\n"
    parts = []
    for i, c in enumerate(output.get('candidates', []), 1):
        rc = c['root_cause']
        parts.append(f"### 候选 {i}：{_label(rc)}（raw={c['raw_confidence']}）\n")
        for e in c.get('evidence', []):
            parts.append(f"- {e['relation']} `{e['source_id']}`：{e['observation'][:200]}")
        for g in c.get('evidence_gaps', []):
            status = (g.get('execution') or {}).get('status')
            parts.append(f"- 缺口（{status}）：{g['missing_observation']} → `{g.get('tool', 'kubectl_read')} {' '.join(g['args'])}`")
        parts.append('')
    return '\n'.join(parts) + '\n'


def tool_results_summary(tool_results: dict) -> str:
    rows = ['| source_id | ok | 查询 | 输出长度 |', '|---|---|---|---|']
    for sid, r in tool_results.items():
        rows.append(f"| {sid} | {'✓' if r['ok'] else '✗'} | `{r['source']['tool']} {' '.join(r['source']['args'])}`"
                    f" | {len(r['output'])} |")
    return '\n'.join(rows) + '\n'
