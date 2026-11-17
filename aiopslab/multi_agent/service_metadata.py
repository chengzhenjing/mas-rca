"""Read service version metadata and configuration changes from Kubernetes JSON snapshots."""

import copy
import hashlib
import json


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


_VALUE_LIMIT = 120


def _compact_spec(spec):
    """Keep only diagnosis-relevant deployment configuration."""
    compact = {k: copy.deepcopy(spec[k]) for k in ('replicas', 'selector') if k in spec}
    template = spec.get('template', {})
    compact_template = {}
    labels = template.get('metadata', {}).get('labels')
    if labels is not None:
        compact_template['metadata'] = {'labels': copy.deepcopy(labels)}
    pod_spec = template.get('spec', {})
    compact_pod = {k: copy.deepcopy(pod_spec[k]) for k in ('nodeSelector', 'serviceAccountName') if k in pod_spec}
    for key in ('containers', 'initContainers'):
        if key in pod_spec:
            compact_pod[key] = [
                {k: copy.deepcopy(container[k]) for k in
                 ('name', 'image', 'command', 'args', 'env', 'ports', 'resources') if k in container}
                for container in pod_spec[key]]
    compact_template['spec'] = compact_pod
    if compact_template:
        compact['template'] = compact_template
    return compact


def _compact_value(value):
    """Keep small values intact; truncate long strings and large nested objects."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= _VALUE_LIMIT else value[:_VALUE_LIMIT] + '…'
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True)
    if len(encoded) <= _VALUE_LIMIT:
        return value
    return encoded[:_VALUE_LIMIT] + '…'


def _compact_changes(changes):
    if changes is None:
        return None
    return [{'field': change['field'], 'before': _compact_value(change.get('before')),
             'after': _compact_value(change.get('after'))} for change in changes]


def _changes(before, after, path=''):
    if before == after:
        return []
    if isinstance(before, dict) and isinstance(after, dict):
        result = []
        for key in sorted(before.keys() | after.keys()):
            field = path + '/' + key.replace('~', '~0').replace('/', '~1')
            if key not in before or key not in after:
                result.append({'field': field, 'before': before.get(key), 'after': after.get(key)})
            else:
                result.extend(_changes(before[key], after[key], field))
        return result
    return [{'field': path or '/', 'before': before, 'after': after}]


def collect_service_metadata(deployments, pods, service_objects=(), *, previous=None, baseline_round_id=None):
    """Inputs are serialized Kubernetes objects, not SDK clients or experiment controls.

    version identifies declared configuration, not an unobserved application Git revision.
    Resolved image digests are recorded separately because zero-replica services have no Pods.
    """
    result = {}
    for deployment in deployments:
        meta = deployment['metadata']
        spec = _compact_spec(deployment['spec'])
        name, namespace = meta['name'], meta.get('namespace')
        labels = spec['template'].get('metadata', {}).get('labels', {})
        service_specs = {}
        for service in service_objects:
            if service['metadata'].get('namespace') != namespace:
                continue
            selector = service['spec'].get('selector', {})
            if service['metadata']['name'] != name and not (selector and all(labels.get(k) == v for k, v in selector.items())):
                continue
            # Generated clusterIP/nodePort values are not release configuration.
            service_specs[service['metadata']['name']] = {k: service['spec'][k] for k in
                ('selector', 'ports', 'type', 'externalName', 'sessionAffinity') if k in service['spec']}
            if 'ports' in service_specs[service['metadata']['name']]:
                service_specs[service['metadata']['name']]['ports'] = [
                    {k: v for k, v in port.items() if k != 'nodePort'} for port in service['spec']['ports']]
        snapshot = {'deployment_spec': spec, 'service_specs': service_specs}
        config_spec = {k: v for k, v in spec.items() if k != 'replicas'}
        version = 'k8s-config:' + _digest({'deployment_spec': config_spec, 'service_specs': service_specs})
        image_ids = {}
        selector = spec['selector'].get('matchLabels', {})
        for pod in pods:
            pod_meta = pod['metadata']
            if pod_meta.get('namespace') != namespace or not selector or not all(
                    pod_meta.get('labels', {}).get(k) == v for k, v in selector.items()):
                continue
            for status in (pod.get('status', {}).get('containerStatuses', []) or []) + (pod.get('status', {}).get('initContainerStatuses', []) or []):
                if status.get('imageID'):
                    image_ids.setdefault(status['name'], set()).add(status['imageID'])
        old = (previous or {}).get(name, {}).get('snapshot')
        changes = _changes(old, snapshot) if old is not None else None
        if previous is not None and name not in previous:
            changes = [{'field': '/', 'before': None, 'after': snapshot}]
        resolved = {k: sorted(v) for k, v in image_ids.items()}
        old_images = (previous or {}).get(name, {}).get('resolved_image_ids', {})
        if changes is not None:
            for container in sorted(old_images.keys() & resolved.keys()):
                if old_images[container] != resolved[container]:
                    changes.append({'field': '/resolved_image_ids/' + container,
                                    'before': old_images[container], 'after': resolved[container]})
        changes = _compact_changes(changes)
        pod_spec = spec['template']['spec']
        result[name] = {'present': True, 'version': version, 'version_source': 'kubernetes_configuration',
                        'declared_version': meta.get('labels', {}).get('app.kubernetes.io/version') or labels.get('app.kubernetes.io/version'),
                        'images': {c['name']: c['image'] for c in pod_spec.get('containers', []) + pod_spec.get('initContainers', [])},
                        'resolved_image_ids': resolved,
                        'snapshot': snapshot, 'change_set': changes,
                        'baseline_round_id': baseline_round_id if changes is not None else None}
    for name, old in (previous or {}).items():
        if name not in result and old.get('snapshot') is not None:
            result[name] = {'present': False, 'version': None, 'snapshot': None,
                            'change_set': _compact_changes(
                                [{'field': '/', 'before': old['snapshot'], 'after': None}]),
                            'baseline_round_id': baseline_round_id}
    return result
