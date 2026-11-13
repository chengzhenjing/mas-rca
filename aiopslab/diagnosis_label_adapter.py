"""Evidence-only, deterministic AIOpsLab label adaptation.

No problem identifiers, expected labels, memory, model or cluster clients enter
this module. Ambiguous competing label pairs cause abstention. This is an
explicit benchmark compatibility policy, not a new root-cause accuracy metric.
"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import shlex

import yaml

POLICY_PATH = Path(__file__).with_name('label_policies') / 'aiopslab_v2.json'
LEVELS = {'Hardware', 'Operating System', 'Virtualization', 'Application'}
TYPES = {'Misconfiguration', 'Code Defect', 'Authentication Issue',
         'Network/Storage Issue', 'Operation Error', 'Dependency Problem'}
ANSI = re.compile(r'\x1b\[[0-9;]*m')
ALIASES = {'svc': 'Service', 'service': 'Service', 'services': 'Service',
           'deploy': 'Deployment', 'deployment': 'Deployment', 'deployments': 'Deployment',
           'pod': 'Pod', 'pods': 'Pod', 'rs': 'ReplicaSet', 'replicaset': 'ReplicaSet',
           'replicasets': 'ReplicaSet', 'node': 'Node', 'nodes': 'Node',
           'cm': 'ConfigMap', 'configmap': 'ConfigMap', 'configmaps': 'ConfigMap',
           'endpoints': 'Endpoints', 'ep': 'Endpoints'}


@dataclass(frozen=True)
class Observation:
    id: str
    command: str
    text: str
    source: str = ''


@dataclass(frozen=True)
class Fact:
    property: str
    namespace: str
    entity: str
    value: object
    evidence_id: str
    excerpt: str


def observations_from_tool_results(tool_results, source=''):
    """Share the same successful-read loader between live Full and replay."""
    result = []
    for role, outputs in tool_results.items():
        for ref, record in outputs.items():
            if record.get('ok') is False: continue
            origin = record.get('source', {})
            args = origin.get('args', [])
            params = origin.get('parameters') or {}
            tool = origin.get('tool', 'kubectl_read')
            if tool == 'exec_shell':
                command = params.get('command')
                if not isinstance(command, str):
                    command = args[0] if isinstance(args, list) and len(args) == 1 and isinstance(args[0], str) else None
                if not command: continue
            elif tool == 'get_logs':
                namespace, service = params.get('namespace'), params.get('service')
                if not (isinstance(namespace, str) and isinstance(service, str)):
                    if not isinstance(args, list) or len(args) < 2 or not all(isinstance(a, str) for a in args[:2]): continue
                    namespace, service = args[:2]
                command = shlex.join(['kubectl', 'logs', 'deployment/' + service, '-n', namespace])
            elif tool == 'kubectl_read':
                if not isinstance(args, list) or not all(isinstance(a, str) for a in args): continue
                command = 'kubectl ' + shlex.join(args)
            else:
                continue
            result.append(Observation(ref, command,
                                      str(record.get('output', '')), f'{source}#/{role}/{ref}'))
    return result


def valid_labels(labels):
    return (isinstance(labels, dict) and labels.get('system_level') in LEVELS
            and labels.get('fault_type') in TYPES)


def load_policy(path=POLICY_PATH):
    data = json.loads(Path(path).read_text())
    seen = set()
    for r in data['rules']:
        if not valid_labels(r) or r['profile'] not in {'core', 'compat'} or r['mechanism'] in seen:
            raise ValueError('Invalid or duplicate label policy rule')
        seen.add(r['mechanism'])
    return data


def stem(name):
    name = str(name).split('/')[-1]
    return re.sub(r'-[a-z0-9]{8,10}(?:-[a-z0-9]{5})?$', '', name)


def command_context(command):
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=';&|')
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return None
    # Keep every read context so typed JSON fields can be bound to their actual
    # queried resource instead of the first command in a compound shell call.
    if any(t in {';', '&&', '||'} for t in tokens):
        pieces = [[]]
        for token in tokens:
            if token in {';', '&&', '||'}: pieces.append([])
            else: pieces[-1].append(token)
        # Echo may label sections, but must not synthesize YAML/JSON evidence.
        echoes = [p for p in pieces if p and p[0] == 'echo']
        if any(not all(re.fullmatch(r'[A-Za-z0-9 _/=-]*', t) for t in p[1:]) for p in echoes):
            return None
        reads = [command_context(shlex.join(p)) for p in pieces if p and p[0] != 'echo']
        if reads and all(r and r['verb'] in {'get', 'describe', 'logs'} for r in reads):
            namespaces = {r['namespace'] for r in reads}
            return {'verb': 'get', 'kind': 'Compound', 'names': [],
                    'namespace': next(iter(namespaces)) if len(namespaces) == 1 else '',
                    'query': command, 'tokens': tokens, 'reads': reads}
        return None
    if '|' in tokens:
        pieces = [[]]
        for token in tokens:
            if token == '|': pieces.append([])
            else: pieces[-1].append(token)
        for part in pieces[1:]:
            if not part: return None
            if part[0] == 'head':
                if not (len(part) == 1 or (len(part) == 2 and re.fullmatch(r'-\d+', part[1]))
                        or (len(part) == 3 and part[1] in {'-n', '-c'} and part[2].isdigit())):
                    return None
            elif part[0] == 'sed':
                if not (len(part) == 3 and part[1] == '-n' and re.fullmatch(r'\d+(?:,(?:\d+|\$))?p', part[2])):
                    return None
            else:
                return None
        tokens = pieces[0]
    if tokens and tokens[0] == 'kubectl':
        tokens = tokens[1:]
    namespace = 'default'
    cleaned = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t in {'-n', '--namespace'} and i + 1 < len(tokens):
            namespace = tokens[i + 1]; i += 2; continue
        if t.startswith('--namespace='):
            namespace = t.split('=', 1)[1]; i += 1; continue
        cleaned.append(t); i += 1
    if any(t in {'-A', '--all-namespaces'} for t in cleaned):
        return None
    if not cleaned or cleaned[0] not in {'get', 'describe', 'logs'}:
        return None
    verb = cleaned[0]
    if len(cleaned) < 2:
        return None
    resource = cleaned[1]
    names = []
    if verb == 'logs':
        kind = 'Pod'
        if '/' in resource:
            k, name = resource.split('/', 1); kind = ALIASES.get(k, k)
        else:
            name = resource
        names = [name]
    else:
        kinds = resource.split(',')
        kind = ALIASES.get(kinds[0], kinds[0])
        if '/' in resource:
            k, name = resource.split('/', 1); kind = ALIASES.get(k, k); names = [name]
        else:
            for token in cleaned[2:]:
                if token.startswith('-'):
                    break
                names += token.split(',')
    return {'verb': verb, 'kind': kind, 'names': names, 'namespace': namespace,
            'query': command, 'tokens': cleaned}


def _documents(text):
    """Parse actual objects, never embedded annotation/config-script strings."""
    try:
        obj = json.loads(text)
    except (ValueError, TypeError):
        # Concatenated jsonpath fields can have a structured leading value.
        # Do not scan arbitrary text/quoted annotations for JSON fragments.
        if text.lstrip().startswith(('{', '[')):
            try:
                obj, _ = json.JSONDecoder().raw_decode(text.lstrip())
                return [obj] if isinstance(obj, (dict, list)) else []
            except ValueError:
                pass
        # kubectl may print multiple YAML objects without '---'. Each top-level
        # apiVersion starts an independently identified object; trailing logs are
        # not interpreted as YAML fields.
        starts = list(re.finditer(r'^apiVersion:', text, re.M))
        if starts:
            result = []
            for i, m in enumerate(starts):
                part = text[m.start():starts[i + 1].start() if i + 1 < len(starts) else len(text)]
                part = re.sub(r'(?m)^---[A-Za-z _-]+---\s*$', '', part)
                part = re.split(r'(?m)^(?:\x1b|\{"(?:level|t)"|20\d\d-\d\d-\d\dT|\[20\d\d-)', part)[0]
                try:
                    value = yaml.safe_load(part)
                    if isinstance(value, dict) and value.get('kind'): result.append(value)
                except yaml.YAMLError:
                    pass
            return result
        try:
            obj = yaml.safe_load(text)
        except yaml.YAMLError:
            return []
    if isinstance(obj, dict) and isinstance(obj.get('items'), list):
        return [v for v in obj['items'] if isinstance(v, dict)]
    return [obj] if isinstance(obj, (dict, list)) else []


def extract_facts(observations):
    facts = []
    for obs in observations:
        ctx = command_context(obs.command)
        text = ANSI.sub('', obs.text)
        if not ctx or ctx['kind'] == 'ConfigMap' or 'failure-admin' in obs.command:
            continue
        if any(r['kind'] == 'ConfigMap' for r in ctx.get('reads', [])):
            continue
        if text.lstrip().startswith(('[ERROR]', 'Error:', 'Error parsing', 'error:')):
            continue
        ns = ctx['namespace']; name = ctx['names'][0] if len(ctx['names']) == 1 else ''

        def add(prop, entity, value, excerpt, namespace=None):
            namespace = ns if namespace is None else namespace
            if entity:
                facts.append(Fact(prop, namespace, stem(entity), value, obs.id, str(excerpt)[:600]))

        def containers(cs, entity, declared=False, namespace=None):
            if not isinstance(cs, list):
                return
            for c in cs:
                if not isinstance(c, dict):
                    continue
                for p in c.get('ports') or []:
                    if isinstance(p, dict) and isinstance(p.get('containerPort'), int):
                        add('container_port', entity, p['containerPort'], p, namespace)
                cmd = c.get('command')
                if isinstance(cmd, list) and cmd:
                    add('declared_command' if declared else 'command', entity,
                        Path(str(cmd[0])).name, cmd, namespace)

        def object_facts(obj, kind, entity, declared=False):
            if not isinstance(obj, dict):
                return
            metadata = obj.get('metadata') or {}
            if not isinstance(metadata, dict): return
            entity = metadata.get('name') or entity
            kind = obj.get('kind') or kind
            obj_ns = metadata.get('namespace') or ns
            if ctx['kind'] != 'Compound' and obj_ns != ns:
                return
            if ctx['kind'] == 'Compound' and not (obj.get('kind') and metadata.get('name') and obj_ns):
                return
            spec = obj.get('spec', obj) or {}
            if not isinstance(spec, dict): return
            if kind == 'Service':
                for p in spec.get('ports') or []:
                    if not isinstance(p, dict): continue
                    if isinstance(p.get('port'), int): add('service_port', entity, p['port'], p, obj_ns)
                    if isinstance(p.get('targetPort'), int): add('service_target', entity, p['targetPort'], p, obj_ns)
                if spec.get('selector'): add('service_selector', entity, spec['selector'], spec['selector'], obj_ns)
            if kind in {'Deployment', 'Pod', 'ReplicaSet'}:
                template = spec.get('template') or {}
                if not isinstance(template, dict): return
                pod = template.get('spec', spec) or {}
                if not isinstance(pod, dict): return
                containers(pod.get('containers', []), entity, declared, obj_ns)
                labels_metadata = (template.get('metadata') or {}) if kind != 'Pod' else metadata
                labels = labels_metadata.get('labels') if isinstance(labels_metadata, dict) else None
                if labels: add('workload_labels', entity, labels, labels, obj_ns)
                selector = pod.get('nodeSelector', {})
                if isinstance(selector, dict) and selector.get('kubernetes.io/hostname'):
                    add('required_hostname', entity, selector['kubernetes.io/hostname'], selector, obj_ns)
                if kind == 'Deployment' and spec.get('replicas') == 0 and not declared:
                    add('replicas', entity, 0, 'spec.replicas=0', obj_ns)
                # A real last-applied command can corroborate expected binary;
                # it is never used as a current Service/Deployment specification.
                annotations = metadata.get('annotations') or {}
                prior = annotations.get('kubectl.kubernetes.io/last-applied-configuration') if isinstance(annotations, dict) else None
                if prior and not declared:
                    try:
                        old = json.loads(prior)
                        oldcs = old['spec'].get('template', {}).get('spec', old['spec']).get('containers', [])
                        containers(oldcs, entity, True, obj_ns)
                    except (ValueError, TypeError, KeyError):
                        pass

        declared = 'last-applied-configuration' in obs.command and 'jsonpath' in obs.command
        for obj in _documents(text):
            if isinstance(obj, dict):
                object_facts(obj, ctx['kind'], name, declared)
                # Partial jsonpath fields with a known queried object.
                if name and ctx['kind'] in {'Deployment', 'Pod', 'ReplicaSet'}:
                    if 'nodeSelector' in obs.command and obj.get('kubernetes.io/hostname'):
                        add('required_hostname', name, obj['kubernetes.io/hostname'], obj)
            elif isinstance(obj, list) and name:
                if ctx['kind'] == 'Service':
                    object_facts({'spec': {'ports': obj}}, 'Service', name)
                if 'containers' in obs.command:
                    containers(obj, name, declared)
                    if '.command' in obs.command and obj and isinstance(obj[0], str):
                        add('declared_command' if declared else 'command', name, Path(obj[0]).name, text)
                    if '.ports' in obs.command:
                        containers([{'ports': obj}], name)
        # Native agents often print several JSON fields separated by echo.
        # Accept only complete typed arrays with an unambiguous queried object,
        # or name-prefixed arrays explicitly emitted by a metadata.name range.
        reads = ctx.get('reads', [ctx])
        if ns:
            for line in text.splitlines():
                prefix = re.match(r'^([\w.-]+)\s+(ports|containers)=', line)
                value_text = line[prefix.end():] if prefix else line.lstrip()
                if not value_text.startswith('['): continue
                try:
                    values, _ = json.JSONDecoder().raw_decode(value_text)
                except ValueError:
                    continue
                if not values or not all(isinstance(v, dict) for v in values): continue
                service_reads = [r for r in reads if r['kind'] == 'Service' and '.spec.ports' in r['query']]
                workload_reads = [r for r in reads if r['kind'] in {'Deployment', 'Pod', 'ReplicaSet'}
                                  and '.ports' in r['query'] and 'containers' in r['query']]
                if all('targetPort' in v and 'port' in v for v in values):
                    choices = {r['names'][0] for r in service_reads if len(r['names']) == 1}
                    entity = prefix[1] if prefix and prefix[2] == 'ports' and service_reads else (
                        next(iter(choices)) if len(choices) == 1 else '')
                    if entity:
                        object_facts({'kind': 'Service', 'metadata': {'name': entity, 'namespace': ns},
                                      'spec': {'ports': values}}, 'Service', entity)
                if all('containerPort' in v for v in values):
                    choices = {r['names'][0] for r in workload_reads if len(r['names']) == 1}
                    entity = prefix[1] if prefix and workload_reads else (next(iter(choices)) if len(choices) == 1 else '')
                    if entity: containers([{'ports': values}], entity)
        if ctx['kind'] == 'Deployment' and name and '.spec.replicas' in obs.command and text.strip() == '0':
            add('replicas', name, 0, text)

        # A jsonpath list command may return one named line for each resource.
        if ctx['kind'] in {'Deployment', 'Pod', 'ReplicaSet'}:
            for line in text.splitlines():
                m = re.match(r'([\w.-]+)(?:[:|](?:command|cmd)=|=)(\[[^\]]*\])', line)
                if m:
                    try:
                        cmd = json.loads(m[2])
                        if cmd: add('command', m[1], Path(cmd[0]).name, line)
                    except (ValueError, TypeError): pass
                    for port in re.findall(r'"containerPort"\s*:\s*(\d+)', line):
                        add('container_port', m[1], int(port), line)
        if ctx['verb'] == 'describe' and name:
            if ctx['kind'] == 'Service':
                for p in re.finditer(r'TargetPort:\s+(?:\S+\s+)?(\d+)/TCP', text):
                    add('service_target', name, int(p[1]), p[0])
                for p in re.finditer(r'^\s*Port:\s+(?:\S+\s+)?(\d+)/TCP', text, re.M):
                    add('service_port', name, int(p[1]), p[0])
            if ctx['kind'] in {'Deployment', 'Pod'}:
                for p in re.finditer(r'^\s*Port(?:s)?:\s+(\d+)/TCP', text, re.M):
                    add('container_port', name, int(p[1]), p[0])
                for m in re.finditer(r'kubernetes.io/hostname=([\w.-]+)', text):
                    add('required_hostname', name, m[1], m[0])
                if re.search(r'Replicas:\s+0 desired', text): add('replicas', name, 0, '0 desired')
        # Wide Service tables identify exposed ports, not container ports.
        for line in text.splitlines():
            m = re.match(r'(?:service/)?([\w.-]+)\s+(?:ClusterIP|NodePort|LoadBalancer)\s+', line)
            if m:
                for port in re.findall(r'(\d+)(?:[:/]\d+)?/TCP', line):
                    add('service_port', m[1], int(port), line)
            if ctx['kind'] == 'Deployment' and re.match(r'NAME\s+READY\s+', text):
                zero = re.match(r'([\w.-]+)\s+0/0\s+', line)
                if zero: add('replicas', zero[1], 0, line)
            for m in re.finditer(r'Scaled down replica set ([\w.-]+) from [1-9]\d* to 0', line):
                add('scaled_zero', m[1], True, line)
        if ctx['kind'] == 'Node' and ctx['verb'] == 'get':
            selector = re.search(r'kubernetes\.io/hostname=([\w.-]+)', obs.command)
            if selector and 'No resources found' in text:
                add('hostname_absent', selector[1], selector[1], text)
            elif not any(t in ctx['tokens'] for t in ['-l', '--selector']) and text.startswith('NAME'):
                nodes = [line.split()[0] for line in text.splitlines()[1:] if line.strip()]
                # Cluster node facts have no namespace; compare them explicitly below.
                facts.append(Fact('node_names', '', '*', nodes, obs.id, text[:600]))
            elif not any(t in ctx['tokens'] for t in ['-l', '--selector']) and not ctx['names']:
                docs = _documents(text)
                if docs and all(isinstance(d, dict) and d.get('kind') == 'Node' for d in docs):
                    nodes = [d['metadata']['name'] for d in docs]
                    facts.append(Fact('node_names', '', '*', nodes, obs.id, json.dumps(nodes)))
        if ctx['verb'] == 'logs' and name:
            for m in re.finditer(r'cmd/([\w-]+)/[^\s:]+', text):
                add('runtime_binary', name, m[1], m[0])
            for m in re.finditer(r'Read database URL:\s*([\w.-]+):(\d+)', text):
                add('db_endpoint', name, [m[1], int(m[2])], m[0])
            if re.search(r'no reachable servers|connection refused|connect:.*refused', text, re.I):
                add('connection_failure', name, True, next((l for l in text.splitlines()
                    if re.search(r'no reachable servers|connection refused|connect:.*refused', l, re.I)), '')[:600])
            if re.search(r'UserNotFound|Could not find user', text):
                add('user_missing', name, True, next(l for l in text.splitlines()
                    if re.search(r'UserNotFound|Could not find user', l)))
            if re.search(r'Authentication failed|SASL.*(?:fail|error)', text, re.I):
                add('authentication_failure', name, True, next(l for l in text.splitlines()
                    if re.search(r'Authentication failed|SASL.*(?:fail|error)', l, re.I)))
    return _deduplicate(facts)


def _deduplicate(facts):
    seen = set(); result = []
    for f in facts:
        key = (f.property, f.namespace, f.entity, json.dumps(f.value), f.evidence_id)
        if key not in seen: seen.add(key); result.append(f)
    return result


def infer_mechanisms(facts, component=None):
    """Require corroborating observed facts; never infer execution from scripts."""
    proofs = []
    scoped_ns = component.get('namespace') if component else None
    scoped_name = stem(component['name']) if component and component.get('name') else None

    def same(a, b):
        return a.namespace == b.namespace and a.entity == b.entity

    def emit(mechanism, anchor, fs):
        if scoped_ns and anchor.namespace != scoped_ns: return
        if scoped_name and anchor.entity != scoped_name: return
        proofs.append({'mechanism': mechanism, 'component': {'namespace': anchor.namespace,
                       'name': anchor.entity}, 'facts': [asdict(f) for f in fs]})

    for f in facts:
        if f.property == 'service_target':
            ports = [p for p in facts if p.property == 'container_port' and same(f, p)]
            selectors = [p for p in facts if p.property == 'service_selector' and same(f, p)]
            labels = [p for p in facts if p.property == 'workload_labels' and same(f, p)]
            if selectors and labels and not any(all(l.value.get(k) == v for k, v in s.value.items())
                                               for s in selectors for l in labels):
                continue
            # Abstain when there is evidence of a matching container port.
            if ports and not any(p.value == f.value for p in ports):
                emit('service_target_port_mismatch', f, [f, *ports])
        if f.property == 'replicas' and f.value == 0:
            events = [p for p in facts if p.property == 'scaled_zero' and same(f, p)]
            if events: emit('deployment_scaled_to_zero', f, [f, *events])
        if f.property == 'required_hostname':
            absent = [p for p in facts if (p.property == 'hostname_absent' and p.value == f.value)
                      or (p.property == 'node_names' and f.value not in p.value)]
            if absent: emit('required_node_absent', f, [f, *absent])
    unique = {}
    for p in proofs:
        key = (p['mechanism'], p['component']['namespace'], p['component']['name'])
        if key not in unique: unique[key] = p
    return list(unique.values())


def adapt_labels(original, observations, *, component=None, profile='core', policy=None):
    """Return a proposal; caller must separately enforce valid submission status.

    An unrecognized/missing original label is not silently repaired here. Evidence
    coverage is still returned for separate submission-failure analysis.
    The legacy 'compat' option is an alias under v2: no benchmark-specific
    application, missing-user, or wrong-binary label mappings are enabled.
    """
    if profile not in {'core', 'compat'}: raise ValueError('Unknown profile')
    policy = policy or load_policy()
    facts = extract_facts(observations)
    proofs = infer_mechanisms(facts, component)
    rules = {r['mechanism']: r for r in policy['rules'] if profile == 'compat' or r['profile'] == 'core'}
    matched = [{**p, 'labels': {k: rules[p['mechanism']][k] for k in ['system_level', 'fault_type']},
                'rule_profile': rules[p['mechanism']]['profile'],
                'note': rules[p['mechanism']].get('note', '')} for p in proofs if p['mechanism'] in rules]
    pairs = {(p['labels']['system_level'], p['labels']['fault_type']) for p in matched}
    proposal = dict(zip(['system_level', 'fault_type'], next(iter(pairs)))) if len(pairs) == 1 else None
    usable = valid_labels(original)
    adapted = proposal if proposal and usable else original
    return {'policy_version': policy['version'], 'profile': profile,
            'original': original, 'adapted': adapted, 'proposal': proposal,
            'changed': bool(proposal and usable and proposal != original),
            'status': ('invalid_submission' if not usable else 'conflict' if len(pairs) > 1
                       else 'matched' if proposal else 'no_supported_rule'),
            'matches': matched, 'fact_count': len(facts),
            'facts': [asdict(f) for f in facts]}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True,
                        help='JSON with original labels, optional component, and observations')
    parser.add_argument('--profile', choices=['core', 'compat'], default='core')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    observations = [Observation(**o) for o in data['observations']]
    if len({o.id for o in observations}) != len(observations):
        raise ValueError('Observation IDs must be unique')
    result = adapt_labels(data.get('original'), observations,
                          component=data.get('component'), profile=args.profile)
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        with args.output.open('x') as f: f.write(encoded)
    else:
        print(encoded, end='')


if __name__ == '__main__': main()
