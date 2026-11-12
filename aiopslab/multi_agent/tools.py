"""Read-only diagnostic tools and verifiable observation metadata."""

import asyncio
import hashlib
import json
import re
import shlex
from datetime import datetime, timezone

def _without_options(args: list[str], names: set[str]) -> list[str]:
    result = []
    i = 0
    while i < len(args):
        option = args[i].split('=')[0]
        if option in names:
            i += 1 if '=' in args[i] else 2
        else:
            result.append(args[i])
            i += 1
    return result


def _current_events(content: str, since: datetime) -> str:
    data = json.loads(content)
    events = data.get('items', [data])
    current = []
    for event in events:
        timestamp = ((event.get('series') or {}).get('lastObservedTime')
                     or event.get('lastTimestamp') or event.get('eventTime')
                     or event.get('metadata', {}).get('creationTimestamp'))
        if not timestamp:
            continue
        observed_at = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
        if observed_at.tzinfo is not None and observed_at >= since:
            current.append({
                'event_uid': event.get('metadata', {}).get('uid'),
                'observed_at': timestamp, 'type': event.get('type'),
                'reason': event.get('reason'), 'message': event.get('message') or event.get('note'),
                'resource': event.get('involvedObject') or event.get('regarding'),
            })
    # Historical first timestamps and cumulative series counts are not exposed.
    return json.dumps({'events_since': since.isoformat(), 'items': current}, ensure_ascii=False)


def _prepare_kubectl(args: list[str], namespace: str, since: datetime) -> tuple[list[str], bool]:
    if not isinstance(args, list) or not args or any(not isinstance(arg, str) for arg in args):
        raise ValueError("args must be a nonempty list of strings")
    if args[0] not in {"get", "describe", "logs", "top"}:
        raise ValueError("Only kubectl get/describe/logs/top are available")
    if any(arg.split("=")[0] in {"-w", "--watch", "-f", "--follow", "--raw"} for arg in args):
        raise ValueError("Watch/follow/raw commands are not available")
    if re.search(r'ground[ _-]?truth|injection[ _-]?target|faulty_service|expected_(?:system_level|fault_type)',
                 ' '.join(args[1:]), re.I):
        raise ValueError("Fault injection control metadata is not diagnostic evidence")
    if any('chaos-mesh.org' in arg or arg.split('/')[0].split('.')[0] in {
        'podchaos', 'networkchaos', 'stresschaos', 'iochaos', 'timechaos', 'chaosengine',
        'chaosexperiment', 'chaosengines', 'chaosexperiments',
    } for arg in args[1:]):
        raise ValueError("Fault injection control metadata is not diagnostic evidence")
    if since.tzinfo is None:
        raise ValueError("Deployment start time must include a timezone")
    for i, arg in enumerate(args):
        if arg in {'-n', '--namespace'} and (i + 1 == len(args) or args[i + 1] != namespace):
            raise ValueError("Requested namespace is outside this deployment")
        if arg.startswith('--namespace=') and arg.split('=', 1)[1] != namespace:
            raise ValueError("Requested namespace is outside this deployment")
    # The model cannot widen the namespace or choose an older time window.
    args = _without_options(args, {'-n', '--namespace'})
    args = [arg for arg in args if arg.split('=')[0] not in {'-A', '--all-namespaces'}]
    args += ['-n', namespace]
    event_names = {'event', 'events', 'ev'}
    event_tokens = [arg for arg in args[1:] if any(
        part.split('/')[0].split('.')[0] in event_names for part in arg.split(',')
    )]
    is_events = bool(event_tokens)
    if is_events:
        if args[0] != 'get' or any(
            part.split('/')[0].split('.')[0] not in event_names
            for token in event_tokens for part in token.split(',')
        ):
            raise ValueError("Read events separately with kubectl get events")
        args = _without_options(args, {'-o', '--output'}) + ['-o', 'json']
    elif args[0] == 'describe':
        args = [arg for arg in args if not arg.startswith('--show-events')]
        args += ['--show-events=false']
    elif args[0] == 'logs':
        args = _without_options(args, {'--since', '--since-time'})
        args = [arg for arg in args if not arg.startswith(('--timestamps', '--prefix'))]
        cutoff = since.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')
        args += ['--timestamps=true', '--prefix=true', '--since-time=' + cutoff]
    return args, is_events


async def _read_kubectl(args: list[str], namespace: str, since: datetime) -> str:
    args, is_events = _prepare_kubectl(args, namespace, since)
    from aiopslab.service.shell import Shell
    content = await asyncio.to_thread(Shell.exec, shlex.join(['kubectl', *args]), timeout=30)
    if is_events and not content.startswith('[ERROR]'):
        content = _current_events(content, since)
    return '$ ' + shlex.join(['kubectl', *args]) + '\n' + content


TOOL = {
    "type": "function",
    "function": {
        "name": "kubectl_read",
        "description": "执行一次只读 kubectl 查询；工具自动限定当前命名空间和部署后的事件/日志。仅支持 get、describe、logs、top。",
        "parameters": {
            "type": "object",
            "properties": {"args": {"type": "array", "items": {"type": "string"},
                                    "description": "kubectl 后的参数，例如 [get, pods, -n, namespace]"}},
            "required": ["args"],
            "additionalProperties": False,
        },
    },
}


def stable_id(prefix, value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return prefix + ':' + hashlib.sha256(encoded.encode()).hexdigest()[:24]


def _text(value):
    return re.sub(r'\s+', ' ', value).strip()


def _empty_listing(output):
    if output.strip().startswith('No resources found'):
        return True
    try:
        data = json.loads(output)
        return isinstance(data, dict) and data.get('items') == []
    except ValueError:
        return False


def query_spec(args):
    """Canonicalize a query without equating different selectors or sampling limits."""
    aliases = {'deploy': 'deployment', 'deployments': 'deployment', 'po': 'pod', 'pods': 'pod',
               'svc': 'service', 'services': 'service', 'cm': 'configmap', 'configmaps': 'configmap',
               'nodes': 'node', 'ev': 'event', 'events': 'event', 'rs': 'replicaset',
               'replicasets': 'replicaset', 'hpa': 'horizontalpodautoscaler',
               'horizontalpodautoscalers': 'horizontalpodautoscaler'}
    value_flags = {'-n': 'namespace', '--namespace': 'namespace', '-o': 'output', '--output': 'output',
                   '-l': 'selector', '--selector': 'selector', '-c': 'container', '--container': 'container',
                   '--field-selector': 'field-selector', '--tail': 'tail', '--since-time': 'since-time',
                   '--since': 'since', '--limit-bytes': 'limit-bytes', '--sort-by': 'sort-by'}
    positional, options = [], {}
    i = 1
    while i < len(args):
        flag, sep, value = args[i].partition('=')
        if flag in value_flags:
            if not sep:
                i += 1
                value = args[i] if i < len(args) else ''
            options[value_flags[flag]] = value
        elif flag.startswith('-'):
            options[flag] = value if sep else True
        else:
            positional.extend(args[i].split('/', 1))
        i += 1
    target = positional[0] if positional else ''
    spec = {'verb': args[0], 'resource': aliases.get(target, target),
            'name': positional[1] if len(positional) == 2 else positional[1:],
            'namespace': options.pop('namespace', None), 'options': options}
    if spec['resource'] == 'node':
        spec['namespace'] = None
    output = options.pop('output', '')
    match = re.fullmatch(r'jsonpath=\{(\.[A-Za-z0-9_.]+)\}', output)
    if match:
        spec['field'] = match[1].replace('.', '/')
    elif output:
        options['output'] = output
    return spec


def enrich_observation(record, excerpt):
    """Locate an excerpt in a unique record; otherwise retain query-level provenance."""
    normalized = _text(excerpt)
    if not record['ok'] or not normalized or normalized not in _text(record['output']):
        raise ValueError('Observation is not a nonempty excerpt of a successful tool result')
    source = record['source']
    spec = (query_spec(source['args']) if source['tool'] == 'kubectl_read' else
            {'verb': source['tool'], 'resource': '', 'parameters': source.get('parameters', {}), 'options': {}})
    scope = record.get('scope')
    source_ref = {'kind': 'query_excerpt', 'query': spec, 'excerpt': normalized}
    time_range = record['time_range']
    value = normalized
    coverage = {'request_key': stable_id('request', spec),
                'complete': normalized == _text(record['output']) and spec['verb'] != 'logs'}
    try:
        data = json.loads(record['output'])
    except (ValueError, TypeError):
        data = None
    if isinstance(data, dict) and 'events_since' in data:
        matches = [e for e in data['items'] if normalized in _text(json.dumps(e, ensure_ascii=False))]
        if len(matches) == 1:
            event = matches[0]
            source_ref = {'kind': 'event', 'event_uid': event.get('event_uid'),
                          'resource': event.get('resource'), 'reason': event.get('reason')}
            time_range = {'start': event['observed_at'], 'end': event['observed_at']}
            value = event
            coverage['complete'] = False
    elif isinstance(data, dict):
        # Only uniquely located scalar fields with actual UID/resourceVersion get snapshot identity.
        try:
            fragment = json.loads('{' + excerpt.strip().rstrip(',') + '}')
        except ValueError:
            fragment = {}
        hits = []
        def walk(obj, path, resource):
            if isinstance(obj, dict):
                if obj.get('kind') and obj.get('metadata', {}).get('uid'):
                    resource, path = obj, ''
                for key, val in obj.items():
                    pointer = path + '/' + key.replace('~', '~0').replace('/', '~1')
                    if len(fragment) == 1 and fragment == {key: val} and not isinstance(val, (dict, list)):
                        hits.append((resource, pointer, val))
                    walk(val, pointer, resource)
            elif isinstance(obj, list):
                for index, val in enumerate(obj):
                    walk(val, path + '/' + str(index), resource)
        walk(data, '', None)
        if len(hits) == 1 and hits[0][0] is not None:
            obj, pointer, field_value = hits[0]
            meta = obj['metadata']
            if meta.get('resourceVersion'):
                value = field_value
                source_ref = {'kind': 'snapshot_field', 'resource_kind': obj['kind'],
                              'namespace': meta.get('namespace'), 'name': meta['name'],
                              'uid': meta['uid'], 'resource_version': meta['resourceVersion'], 'field': pointer}
                # The version identifies the data snapshot; query acquisition times stay in provenance.
                time_range = None
                request = {'verb': 'get', 'resource': obj['kind'].lower(), 'name': meta['name'],
                           'namespace': meta.get('namespace'), 'options': {}, 'field': pointer}
                coverage = {'request_key': stable_id('request', request), 'complete': True}
    elif 'field' in spec and isinstance(data, (str, int, float, bool)):
        value = data
    elif spec['verb'] == 'logs':
        matches = [line for line in record['output'].splitlines() if normalized in _text(line)]
        if len(matches) == 1:
            match = re.match(r'\[([^]]+)\]\s+(\d{4}-\d\d-\d\dT\S+)\s+(.*)', matches[0])
            if match:
                source_ref = {'kind': 'log_record', 'namespace': spec['namespace'], 'stream': match[1]}
                time_range = {'start': match[2], 'end': match[2]}
                value = match[3]
    if spec['verb'] == 'get' and _empty_listing(record['output']):
        target = json.loads(json.dumps(spec))
        target['options'].pop('output', None)
        source_ref = {'kind': 'empty_listing', 'query': target}
        value = []
        coverage = {'request_key': stable_id('request', target), 'complete': True}
    identity = {'scope': scope, 'source_ref': source_ref, 'time_range': time_range, 'value': value}
    return {'observation_id': stable_id('observation', identity), 'source_ref': source_ref,
            'observed_time_range': time_range, 'value': value, 'coverage': coverage, 'scope': scope}


async def check_gap(gap, namespace, since, *, reader=_read_kubectl, previous_results=None):
    """Check policy and actual access; never treat a probe as the expert's existing evidence."""
    now = datetime.now(timezone.utc).isoformat()
    result = {'status': 'unavailable', 'checked_at': now, 'tool': gap['tool'],
              'args': gap['args'], 'output': '', 'reason': '',
              'scope': {'namespace': namespace, 'started_at': since.isoformat()}}
    if re.search(r'注入(?:的)?(?:目标|对象)|故障注入配置|标准答案|ground[ _-]?truth|'
                 r'injection[ _-]?target|faulty_service|expected_(?:system_level|fault_type)',
                 gap['missing_observation'] + ' ' + ' '.join(gap['args']), re.I):
        return {**result, 'status': 'forbidden', 'reason': 'Experiment control or ground-truth information'}
    if gap['tool'] != 'kubectl_read':
        return {**result, 'reason': 'Unregistered tool'}
    try:
        args, _ = _prepare_kubectl(gap['args'], namespace, since)
    except ValueError as exc:
        return {**result, 'status': 'forbidden', 'reason': str(exc)}
    result.update(args=args, request_key=stable_id('request', query_spec(args)))
    for record in (previous_results or {}).values():
        try:
            old_args, _ = _prepare_kubectl(record['source']['args'], namespace, since)
        except ValueError:
            continue
        if query_spec(old_args) == query_spec(args):
            if _empty_listing(record.get('output', '')):
                spec = query_spec(args); spec['options'].pop('output', None)
                result['request_key'] = stable_id('request', spec)
            return {**result, 'status': 'already_requested', 'reason': 'Query already attempted by this expert'}
    try:
        raw = await reader(args, namespace, since)
    except (ValueError, RuntimeError) as exc:
        return {**result, 'reason': str(exc)}
    output = raw.split('\n', 1)[1] if raw.startswith('$ ') else raw
    result['output'] = output
    if not output.strip() or output.startswith('[ERROR]'):
        result['reason'] = output or 'No accessible data returned'
    else:
        result['status'] = 'available'
        if _empty_listing(output):
            spec = query_spec(args); spec['options'].pop('output', None)
            result['request_key'] = stable_id('request', spec)
    return result


