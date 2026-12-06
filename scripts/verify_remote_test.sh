#!/usr/bin/env bash
set -uo pipefail

BASE=/home/aiopslab-test
PROJECT="$BASE/AIOpsLab"
source "$BASE/env.sh"
cd "$PROJECT"
mkdir -p logs

"$PROJECT/venv/bin/python" -m pip install pytest pytest-asyncio

"$PROJECT/venv/bin/python" -m pytest -m 'not integration' -q > logs/offline-tests.log 2>&1
offline_rc=$?
tail -30 logs/offline-tests.log

"$PROJECT/venv/bin/python" -m pytest tests/integration/smoke_test.py -v -s > logs/integration-smoke.log 2>&1
integration_rc=$?
tail -60 logs/integration-smoke.log

printf '\n--- API verification ---\n'
curl -fsS http://127.0.0.1:1818/health
printf '\n'
curl -fsS http://127.0.0.1:1818/problems > "$BASE/problems.json"
curl -fsS http://127.0.0.1:1818/agents > "$BASE/agents.json"
"$PROJECT/venv/bin/python" - <<'PY'
import json
from pathlib import Path
base = Path('/home/aiopslab-test')
problems = json.loads((base / 'problems.json').read_text())
agents = json.loads((base / 'agents.json').read_text())
assert 'noop_detection_hotel_reservation-1' in problems
assert problems and agents
print(f'problem_count={len(problems)}')
print(f'agent_count={len(agents)}')
print('noop_smoke_problem_registered=true')
PY

printf '\n--- final status ---\n'
kubectl get nodes
systemctl is-active aiopslab-test
docker info --format 'DockerRootDir={{.DockerRootDir}}'
printf 'offline_tests_rc=%s\nintegration_smoke_rc=%s\n' "$offline_rc" "$integration_rc"

if [[ "$offline_rc" != 0 || "$integration_rc" != 0 ]]; then
  exit 1
fi
