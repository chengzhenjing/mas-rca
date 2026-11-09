"""--no-calibration: run_round must skip calibrate_workspace and keep the assessed confidence."""
import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

run_diagnosis = pytest.importorskip('run_diagnosis')

ASSESSED = {'scope': {'namespace': 'ns', 'started_at': '2026-01-01T00:00:00+00:00'},
            'candidates': {'c': {'id': 'c', 'component': {'namespace': 'ns', 'kind': 'Deployment', 'name': 'svc'},
                                 'system_level': 'Virtualization', 'fault_type': 'Operation Error',
                                 'confidence': 0.6, 'gap_ids': [], 'assessment': {
                                     'supporting_evidence_ids': [], 'contradicting_evidence_ids': [], 'reason': 'x'}}},
            'evidence': {}, 'relations': [], 'votes': [], 'gaps': [], 'closed_gaps': []}


def run(monkeypatch, tmp_path, calibrate, team_result=None):
    calibrator = AsyncMock(return_value={**ASSESSED, 'memory_calibration': {'method': 'llm'}})
    monkeypatch.setattr(run_diagnosis, 'calibrate_workspace', calibrator)
    monkeypatch.setattr(run_diagnosis, 'assess_workspace', AsyncMock(return_value=ASSESSED))
    monkeypatch.setattr(run_diagnosis, 'diagnose_team', AsyncMock(return_value=team_result or {}))
    monkeypatch.setattr(run_diagnosis, 'collect_services', lambda *a, **k: {})
    monkeypatch.setattr(run_diagnosis, 'ExpertAgent', lambda *a, **k: None)
    team = SimpleNamespace(ids=[], roles=[])
    trace = SimpleNamespace(section=lambda *a, **k: None)
    result = asyncio.run(run_diagnosis.run_round(
        1, team, client=None, model='m', orch=None, namespace='ns', memory=None,
        started=datetime(2026, 1, 1, tzinfo=timezone.utc),
        context={'application_name': 'app'}, experiences=[{'round_id': 'old'}], incident_id='i',
        folder=tmp_path, trace=trace, llm_call=None, calibrate=calibrate))
    return result, calibrator


def test_calibration_runs_by_default(monkeypatch, tmp_path):
    result, calibrator = run(monkeypatch, tmp_path, True)
    calibrator.assert_awaited_once()
    assert result.workspace['memory_calibration']['method'] == 'llm'


def test_no_calibration_keeps_assessed_confidence(monkeypatch, tmp_path):
    result, calibrator = run(monkeypatch, tmp_path, False)
    calibrator.assert_not_called()
    assert result.workspace['candidates']['c']['confidence'] == 0.6
    assert result.workspace['memory_calibration'] == {'method': 'disabled', 'round_ids': []}


def test_run_round_classifies_output_validation_separately_from_execution(monkeypatch, tmp_path):
    result, _ = run(monkeypatch, tmp_path, False, team_result={
        'app_service': run_diagnosis.DiagnosisOutputError('invalid evidence'),
        'db_middleware': ValueError('tool execution error'),
    })
    assert result.errors['app_service']['stage'] == 'output_validation'
    assert result.errors['db_middleware']['stage'] == 'execution'
