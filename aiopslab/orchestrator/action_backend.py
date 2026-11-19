"""Shared native action dispatch for text agents and multi-agent function calls."""

import asyncio
import inspect
import json
import threading


class NativeActionBackend:
    name = 'aiopslab_native'

    def __init__(self, problem, masked_actions=None):
        self.problem = problem
        available_actions = problem.get_available_actions()
        self.masked_actions = sorted(set(masked_actions or []))
        unknown = set(self.masked_actions) - available_actions.keys()
        if unknown:
            raise ValueError(f'Cannot mask unregistered native actions: {sorted(unknown)}')
        self.actions = {
            name: description for name, description in available_actions.items()
            if name not in self.masked_actions
        }
        self._lock = threading.RLock()

    def signature(self, name):
        if name not in self.actions:
            raise ValueError(f'Unknown native action: {name}')
        return inspect.signature(getattr(self.problem.actions, name))

    def perform(self, name, *args, **kwargs):
        self.signature(name).bind(*args, **kwargs)
        # Experts share a live environment. Serialize commands, not their model reasoning.
        with self._lock:
            return self.problem.perform_action(name, *args, **kwargs)

    def parameters_from_args(self, name, args):
        if name == 'submit':
            raise ValueError('Only the coordinator may submit the final diagnosis')
        signature = self.signature(name)
        bound = signature.bind(*args)
        for key, value in bound.arguments.items():
            annotation = signature.parameters[key].annotation
            if annotation is int:
                bound.arguments[key] = int(value)
        return dict(bound.arguments)

    @property
    def tools(self):
        tools = []
        for name, description in self.actions.items():
            if name == 'submit':
                continue
            properties, required = {}, []
            for key, parameter in self.signature(name).parameters.items():
                properties[key] = {'type': 'integer' if parameter.annotation is int else 'string'}
                if parameter.default is inspect.Parameter.empty:
                    required.append(key)
                else:
                    properties[key]['default'] = parameter.default
            tools.append({'type': 'function', 'function': {'name': name, 'description': description,
                          'parameters': {'type': 'object', 'properties': properties,
                                         'required': required, 'additionalProperties': False}}})
        return tools

    async def execute(self, name, parameters):
        if name == 'submit':
            raise ValueError('Only the coordinator may submit the final diagnosis')
        if not isinstance(parameters, dict):
            raise ValueError('Native action parameters must be an object')
        output = await asyncio.to_thread(self.perform, name, **parameters)
        return output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, default=str)

    def check_gap(self, gap, previous_results):
        """Validate a planned action without executing an arbitrary shell command as a hidden probe."""
        parameters = self.parameters_from_args(gap['tool'], gap['args'])
        source = {'tool': gap['tool'], 'parameters': parameters}
        duplicate = any(r['source'].get('tool') == source['tool'] and
                        r['source'].get('parameters') == parameters for r in previous_results.values())
        return {'status': 'already_requested' if duplicate else 'unverified',
                'reason': 'Action already attempted' if duplicate else 'Registered native action; not executed during gap validation',
                'tool': gap['tool'], 'args': gap['args'], 'output': '', 'parameters': parameters}
