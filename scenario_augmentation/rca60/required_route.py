"""Resolve a matched-branch prediction against the observed required call path."""

from collections import defaultdict
import json
from urllib.parse import urlsplit

from paper_experiments.core import ranked


def walk(start, edges):
    route = []
    while start and start not in route:
        route.append(start)
        targets = edges.get(start, ())
        if len(targets) != 1:
            return route, False
        start, = targets
    return route, start is None


def observed_routes(llm_calls):
    edges, optional, seen = defaultdict(set), defaultdict(set), set()
    for call in llm_calls:
        for message in call["messages"]:
            content = message.get("content")
            if message["role"] != "tool" or not isinstance(content, str) or "MAIN_NEXT" not in content:
                continue
            try:
                record = json.loads(content)
                source = record["source"]
                params = source["parameters"]
                record_id = record["record_id"]
                if (source["tool"] != "inspect_config" or params["view"] != "deployment"
                        or not record["ok"] or record_id in seen):
                    continue
                output = json.loads(record["output"])
                name = output["name"]
                if output["kind"] != "Deployment" or name != params["service"]:
                    continue
                containers = [
                    {item["name"]: item.get("value", "") for item in container["env"]}
                    for container in output["containers"]
                ]
                routes = [values for values in containers if "MAIN_NEXT" in values]
                if len(routes) != 1:
                    continue
                values, = routes
                target = urlsplit(values["MAIN_NEXT"]).hostname
                if values["MAIN_NEXT"] and target is None:
                    continue
                sides = {urlsplit(url).hostname for field in ("BACKGROUND_NEXT", "INDEPENDENT_NEXTS")
                         for url in values.get(field, "").split(",") if url}
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
            seen.add(record_id)
            edges[name].add(target)
            optional[name].update(sides - {None})
    route, complete = walk("frontend", edges)
    side_services = {
        node for service in route for start in optional[service] for node in walk(start, edges)[0]
    } - set(route)
    return route, complete, side_services


def reconcile_prediction(prediction, rounds, llm_calls):
    route, complete, side_services = observed_routes(llm_calls)
    if not complete or prediction["component"]["name"] not in side_services:
        return prediction, route
    last = rounds[-1]["workspace"]
    required = set(route[1:])
    return next((item for item in ranked(last) if item["component"]["name"] in required), prediction), route
