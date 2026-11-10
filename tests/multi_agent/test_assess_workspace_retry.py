"""Test assess_workspace retry logic when LLM omits candidates."""

import asyncio
import json
import unittest
from datetime import datetime, timezone

from aiopslab.multi_agent.evidence_workspace import assess_workspace, _ASSESS_MAX_RETRIES

NS = 'test-ns'
START = datetime(2026, 11, 10, 0, tzinfo=timezone.utc)
SCOPE = {'namespace': NS, 'started_at': START.isoformat()}
TR = {'start': START.isoformat(), 'end': '2026-11-10T00:01:00Z'}


def _candidate(name):
    return {
        'root_cause': {'component': {'namespace': NS, 'kind': 'Deployment', 'name': name},
                       'system_level': 'Application', 'fault_type': 'Misconfiguration'},
        'raw_confidence': 0.5,
        'evidence': [{'observation': f'obs-{name}', 'relation': 'SUPPORTS',
                      'source': {'tool': 'kubectl_read', 'args': ['get', 'pod', '-n', NS]},
                      'time_range': TR,
                      'source_ref': {'kind': 'query_excerpt',
                                     'source': {'tool': 'kubectl_read', 'args': ['get', 'pod', '-n', NS]},
                                     'excerpt': f'obs-{name}'},
                      'observed_time_range': TR,
                      'value': f'obs-{name}',
                      'coverage': [{'complete': True, 'request_key': f'rk-{name}'}]}],
        'evidence_gaps': [],
    }


EXPERT_OUTPUTS = {
    'agent_a': {'scope': SCOPE, 'candidates': [_candidate('svc-a'), _candidate('svc-b')]},
}

FULL_RESPONSE = json.dumps({'closed_gaps': [], 'candidates': [
    {'candidate_id': 'C1', 'confidence': 0.8,
     'supporting_evidence_ids': [], 'contradicting_evidence_ids': [], 'reason': 'ok'},
    {'candidate_id': 'C2', 'confidence': 0.3,
     'supporting_evidence_ids': [], 'contradicting_evidence_ids': [], 'reason': 'low'},
]})


class TestAssessWorkspaceRetry(unittest.TestCase):

    def test_success_on_first_attempt(self):
        """Should return assessed workspace without retrying when LLM scores all candidates."""
        calls = []

        async def llm(messages, name='assess'):
            calls.append(name)
            return FULL_RESPONSE

        result = asyncio.run(assess_workspace(EXPERT_OUTPUTS, llm))
        self.assertIsNone(result.get('assessment_error'))
        self.assertEqual(result['assessment']['attempts'], 1)
        self.assertEqual(len(calls), 1)

    def test_retry_on_missing_candidate(self):
        """Should retry and succeed when first attempt omits a candidate."""
        calls = []

        async def llm(messages, name='assess'):
            calls.append(name)
            if len(calls) == 1:
                # Only return C1, omit C2
                return json.dumps({'closed_gaps': [], 'candidates': [
                    {'candidate_id': 'C1', 'confidence': 0.8,
                     'supporting_evidence_ids': [], 'contradicting_evidence_ids': [], 'reason': 'ok'},
                ]})
            return FULL_RESPONSE  # retry returns all

        result = asyncio.run(assess_workspace(EXPERT_OUTPUTS, llm))
        self.assertIsNone(result.get('assessment_error'))
        self.assertEqual(result['assessment']['attempts'], 2)
        self.assertEqual(len(calls), 2)
        # Retry message should contain missing candidate alias hint
        retry_user_msg = calls[1]  # name of second call
        self.assertIn('attempt', retry_user_msg)

    def test_retry_hint_in_messages(self):
        """The retry message should reference the missing candidate alias."""
        retry_messages = []

        async def llm(messages, name='assess'):
            if len(retry_messages) == 0 and len(messages) == 2:
                # First call: omit C2
                return json.dumps({'closed_gaps': [], 'candidates': [
                    {'candidate_id': 'C1', 'confidence': 0.8,
                     'supporting_evidence_ids': [], 'contradicting_evidence_ids': [], 'reason': 'ok'},
                ]})
            retry_messages.append(messages)
            return FULL_RESPONSE

        result = asyncio.run(assess_workspace(EXPERT_OUTPUTS, llm))
        self.assertIsNone(result.get('assessment_error'))
        self.assertTrue(len(retry_messages) > 0)
        # Last user message in retry should mention missing alias
        last_user = next(m['content'] for m in reversed(retry_messages[0]) if m['role'] == 'user')
        self.assertIn('C2', last_user)

    def test_assessment_error_after_all_retries_exhausted(self):
        """Should record assessment_error on workspace when all retries fail."""
        calls = []

        async def llm(messages, name='assess'):
            calls.append(name)
            # Always omit C2
            return json.dumps({'closed_gaps': [], 'candidates': [
                {'candidate_id': 'C1', 'confidence': 0.8,
                 'supporting_evidence_ids': [], 'contradicting_evidence_ids': [], 'reason': 'ok'},
            ]})

        result = asyncio.run(assess_workspace(EXPERT_OUTPUTS, llm))
        self.assertIn('assessment_error', result)
        self.assertEqual(result['assessment_error']['type'], 'ValueError')
        self.assertIn('every candidate exactly once', result['assessment_error']['message'])
        self.assertEqual(len(calls), 1 + _ASSESS_MAX_RETRIES)


if __name__ == '__main__':
    unittest.main()
