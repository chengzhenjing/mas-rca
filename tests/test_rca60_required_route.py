import json

from scenario_augmentation.rca60.required_route import reconcile_prediction


def deployment(service, required, optional="", record_id=None):
    def url(name):
        return f"http://{name}:8080/work" if name else ""

    output = {"kind": "Deployment", "name": service, "containers": [{"env": [
        {"name": "MAIN_NEXT", "value": url(required)},
        {"name": "BACKGROUND_NEXT", "value": url(optional)},
    ]}]}
    return {"role": "tool", "content": json.dumps({
        "source": {"tool": "inspect_config", "parameters": {"service": service, "view": "deployment"}},
        "ok": True, "record_id": record_id or service, "output": json.dumps(output),
    })}


def test_required_route_changes_only_an_observed_optional_candidate():
    messages = [deployment("frontend", "relay", "side"), deployment("relay", "required"),
                deployment("required", ""), deployment("side", "")]
    required = {"id": "2", "confidence": 0.75, "component": {"name": "required"}}
    side = {"id": "1", "confidence": 0.90, "component": {"name": "side"}}
    rounds = [{"workspace": {"candidates": [side, required]}}]

    revised, route = reconcile_prediction(side, rounds, [{"messages": messages}])
    assert revised is required
    assert route == ["frontend", "relay", "required"]
    assert reconcile_prediction(required, rounds, [{"messages": messages}])[0] is required
    assert reconcile_prediction(side, rounds, [{"messages": messages[:2]}])[0] is side
    ambiguous = messages + [deployment("relay", "other", record_id="different-config")]
    assert reconcile_prediction(side, rounds, [{"messages": ambiguous}])[0] is side
