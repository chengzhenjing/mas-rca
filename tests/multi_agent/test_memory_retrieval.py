import copy
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from aiopslab.multi_agent.memory_retrieval import (
    CHUNK_CHARS, OpenAIEmbeddingEncoder, SemanticMemoryRetriever, evidence_chunks)


class Encoder:
    model, base_url, identity = 'fake-semantic', 'http://test', 'model-A'

    def __init__(self):
        self.inputs = []

    def encode(self, texts):
        self.inputs.extend(texts)
        # Simulate an encoder relating different wording across languages.
        return [[1, 0] if any(t in text for t in ['用户不存在', 'account absent']) else [0, 1]
                for text in texts]


def record(observations, **extra):
    return {'round_id': 'old', 'context': {'application': 'app-a', 'symptom': 'service failure'},
            'services': {'mongo-a': {}},
            'observed_evidence': {f'e{i}': {'value': text} for i, text in enumerate(observations)}, **extra}


def score(retriever, records):
    return retriever.score(context={'symptom': 'account absent'}, services={},
                           observations={}, records=records)


def test_semantic_encoder_can_rank_differently_worded_manifestations():
    encoder = Encoder()
    retriever = SemanticMemoryRetriever(encoder)
    records = [record(['connection timeout']), record(['数据库用户不存在'])]
    scores = score(retriever, records)
    assert scores[1]['symptom_similarity'] > scores[0]['symptom_similarity']
    assert scores[1]['method'] == 'rag_semantic_v1'
    assert scores[1]['observation_ids'] == ['e0']


def test_incident_chunking_returns_relevant_observations_first_and_one_result_per_incident():
    retriever = SemanticMemoryRetriever(Encoder())
    observations = ['neutral log ' + 'x' * 1180] * 5
    observations = [f'{i}: {text}' for i, text in enumerate(observations)] + ['数据库用户不存在']
    r = record(observations)
    original = copy.deepcopy(r)
    chunks = evidence_chunks(r['context'], r['services'], r['observed_evidence'])
    assert len(chunks) > 1 and all(len(c['text']) <= CHUNK_CHARS for c in chunks)
    [result] = score(retriever, [r])
    assert result['symptom_similarity'] == 1
    assert result['observation_ids'].index('e5') < result['observation_ids'].index('e0')
    assert r == original


def test_persistent_vector_cache_reuses_same_model_and_invalidates_changed_model_or_observations(tmp_path):
    encoder = Encoder()
    retriever = SemanticMemoryRetriever(encoder, cache_dir=tmp_path)
    records = [record(['数据库用户不存在'])]
    first = score(retriever, records)
    calls = len(encoder.inputs)
    assert score(retriever, records) == first and len(encoder.inputs) == calls
    other = Encoder()
    assert score(SemanticMemoryRetriever(other, cache_dir=tmp_path), records) == first
    assert not other.inputs
    records[0]['observed_evidence']['e0']['value'] += ' changed'
    score(SemanticMemoryRetriever(other, cache_dir=tmp_path), records)
    assert len(other.inputs) == 1
    different_model = Encoder(); different_model.identity = 'model-B'
    score(SemanticMemoryRetriever(different_model, cache_dir=tmp_path), records)
    assert len(different_model.inputs) == 2
    assert all('用户' not in p.read_text() for p in tmp_path.iterdir())  # vectors only


def test_index_text_does_not_contain_labels_roles_or_candidate_judgments():
    encoder = Encoder()
    records = [record(['neutral'], ground_truth={'fault_type': 'secret-label'}, selected_roles=['secret-role'])]
    score(SemanticMemoryRetriever(encoder), records)
    assert all('secret-label' not in t and 'secret-role' not in t for t in encoder.inputs)
    assert '<resource>' in evidence_chunks({'symptom': 'mongo-a failed'}, {'mongo-a': {}}, {})[0]['text']


@pytest.mark.parametrize('vector', [[0, 0], [float('nan'), 1], [True, 1], []])
def test_invalid_embeddings_fail_explicitly(vector):
    encoder = Encoder(); encoder.encode = lambda texts: [vector for _ in texts]
    with pytest.raises(ValueError, match='Embedding'):
        score(SemanticMemoryRetriever(encoder), [record(['test'])])


def test_embedding_service_failure_does_not_fall_back_to_lexical_retrieval():
    encoder = Encoder()
    def fail(texts):
        raise RuntimeError('embedding unavailable')
    encoder.encode = fail
    with pytest.raises(RuntimeError, match='embedding unavailable'):
        score(SemanticMemoryRetriever(encoder), [record(['test'])])


def test_api_adapter_batches_and_restores_response_order(monkeypatch):
    client = MagicMock()
    client.embeddings.create.side_effect = lambda **k: SimpleNamespace(
        data=[SimpleNamespace(index=i, embedding=[i + 1., 1.]) for i in reversed(range(len(k['input'])))],
        usage=SimpleNamespace(total_tokens=12))
    monkeypatch.setattr('aiopslab.multi_agent.memory_retrieval.OpenAI', lambda **k: client)
    encoder = OpenAIEmbeddingEncoder(api_key='test-only')
    result = encoder.encode([str(i) for i in range(11)])
    assert result[:2] == [[1., 1.], [2., 1.]] and len(result) == 11
    assert encoder.calls == 2 and encoder.tokens == 24 and encoder.texts == 11
    assert client.embeddings.create.call_args.kwargs['encoding_format'] == 'float'
