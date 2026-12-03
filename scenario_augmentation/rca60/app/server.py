#!/usr/bin/env python3
"""Dependency-free RCA60 chain service, continuous workload, and entry probe."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SERVICE = os.environ.get("SERVICE_NAME", "unknown")
PORT = int(os.environ.get("PORT", "8080"))
MAIN_NEXT = os.environ.get("MAIN_NEXT", "")
INDEPENDENT_NEXTS = tuple(item for item in os.environ.get("INDEPENDENT_NEXTS", "").split(",") if item)
BACKGROUND_NEXT = os.environ.get("BACKGROUND_NEXT", "")
LOAD_TARGET = os.environ.get("RCA_LOAD_TARGET", "")
LOAD_INTERVAL = int(os.environ.get("RCA_LOAD_INTERVAL_MS", "100")) / 1000
COUNTERS = Counter()
LOCK = threading.Lock()


def emit(event: str, **fields) -> None:
    print(json.dumps({"event": event, "service": SERVICE, **fields}, ensure_ascii=False), flush=True)


def request(url: str, trace_id: str, timeout: float = 2.0) -> tuple[int, dict]:
    started = time.monotonic()
    req = urllib.request.Request(url, headers={"X-Trace-Id": trace_id, "X-API-Version": "v1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            status = response.status
            raw = response.read()
    except urllib.error.HTTPError as exc:
        status = exc.code
        raw = exc.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        elapsed = round((time.monotonic() - started) * 1000, 2)
        emit("downstream_error", trace_id=trace_id, peer=url, error=f"{type(exc).__name__}: {exc}", duration_ms=elapsed)
        return 503, {"error": f"{type(exc).__name__}: {exc}", "peer": url}
    elapsed = round((time.monotonic() - started) * 1000, 2)
    try:
        body = json.loads(raw or b"{}")
    except json.JSONDecodeError:
        body = {"raw": raw[:500].decode("utf-8", errors="replace")}
    emit("downstream_response", trace_id=trace_id, peer=url, status=status, duration_ms=elapsed)
    return status, body


def call_side(url: str, trace_id: str, kind: str) -> dict:
    status, body = request(url, trace_id)
    return {"kind": kind, "peer": url, "status": status, "body": body}


class Handler(BaseHTTPRequestHandler):
    server_version = "RCA60/1.0"

    def log_message(self, fmt, *args) -> None:
        return

    def _send(self, status: int, payload: dict | list | None = None, content_type: str = "application/json") -> None:
        raw = payload if isinstance(payload, str) else json.dumps(payload or {}, ensure_ascii=False)
        data = raw.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802 - stdlib HTTP API
        with LOCK:
            COUNTERS[self.path] += 1
        if self.path == "/healthz":
            self._send(200, {"status": "alive", "service": SERVICE})
            return
        if self.path == "/ready":
            forced = os.environ.get("RCA_FORCE_NOT_READY", "0") == "1"
            self._send(503 if forced else 200, {"status": "not_ready" if forced else "ready", "service": SERVICE})
            return
        if self.path == "/metrics":
            with LOCK:
                lines = [
                    f'rca60_requests_total{{service="{SERVICE}",path="{path}"}} {count}'
                    for path, count in sorted(COUNTERS.items())
                ]
            self._send(200, "\n".join(lines) + "\n", content_type="text/plain; version=0.0.4")
            return
        if self.path != "/work":
            self._send(404, {"error": "unknown endpoint", "path": self.path})
            return
        started = time.monotonic()
        trace_id = self.headers.get("X-Trace-Id") or uuid.uuid4().hex
        emit("request_received", trace_id=trace_id, api_version=self.headers.get("X-API-Version", ""))
        side_results = [call_side(url, trace_id, "independent") for url in INDEPENDENT_NEXTS]
        if BACKGROUND_NEXT:
            side_results.append(call_side(BACKGROUND_NEXT, trace_id, "background"))
        accepted = os.environ.get("RCA_ACCEPT_VERSION", "v1")
        requested = self.headers.get("X-API-Version", "v1")
        business_error = int(os.environ.get("RCA_BUSINESS_ERROR", "0"))
        if accepted != requested:
            status = 422
            payload = {"service": SERVICE, "error": "api_version_mismatch", "accepted": accepted, "requested": requested}
        elif business_error:
            status = business_error
            payload = {"service": SERVICE, "error": "business_processing_failed", "stage": "business_processing"}
        elif MAIN_NEXT:
            status, downstream = request(MAIN_NEXT, trace_id)
            payload = {"service": SERVICE, "main": {"peer": MAIN_NEXT, "status": status, "body": downstream}, "side": side_results}
        else:
            status = 200
            payload = {"service": SERVICE, "result": "ok", "side": side_results}
        duration = round((time.monotonic() - started) * 1000, 2)
        emit(
            "request_complete", trace_id=trace_id, status=status, duration_ms=duration,
            api_version=requested, accepted_version=accepted,
            main_peer=MAIN_NEXT or None,
            side_statuses=[{"kind": item["kind"], "peer": item["peer"], "status": item["status"]} for item in side_results],
            error=payload.get("error") if isinstance(payload, dict) else None,
        )
        self._send(status, payload)


def probe(url: str) -> int:
    trace_id = uuid.uuid4().hex
    status, body = request(url, trace_id)
    print(json.dumps({"probe": "frontend_business", "trace_id": trace_id, "url": url, "status": status, "body": body}, ensure_ascii=False), flush=True)
    return 0 if status == 200 else 3


def load_loop() -> None:
    while True:
        started = time.monotonic()
        trace_id = uuid.uuid4().hex
        status, _ = request(LOAD_TARGET, trace_id)
        emit("frontend_business_sample", trace_id=trace_id, status=status)
        time.sleep(max(0.001, LOAD_INTERVAL - (time.monotonic() - started)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", metavar="URL")
    args = parser.parse_args()
    if args.probe:
        return probe(args.probe)
    if LOAD_TARGET:
        threading.Thread(target=load_loop, daemon=True).start()
    emit("service_started", port=PORT, main_next=MAIN_NEXT or None, independent_nexts=INDEPENDENT_NEXTS, background_next=BACKGROUND_NEXT or None)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
