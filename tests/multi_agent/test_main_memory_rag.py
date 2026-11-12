import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

run_diagnosis = pytest.importorskip('run_diagnosis')


@pytest.mark.parametrize('use_memory', [True, False])
def test_main_injects_retriever_logs_usage_and_keeps_frozen_snapshot_unchanged(monkeypatch, tmp_path, use_memory):
    settings = {'QWEN_API_KEY': 'test-only', 'QWEN_BASE_URL': 'http://test', 'QWEN_MODEL': 'chat-test'}
    monkeypatch.setattr(run_diagnosis, 'dotenv_values', lambda *a: settings)
    client = AsyncMock()
    monkeypatch.setattr(run_diagnosis, 'AsyncOpenAI', lambda **k: client)
    usage = {'method': 'rag_semantic_v1', 'model': 'embedding-test',
             'embedding_calls': 0, 'embedding_texts': 0, 'embedding_tokens': 0}
    retriever = MagicMock()
    retriever.metadata.side_effect = lambda: dict(usage)
    factory = MagicMock(return_value=retriever)
    monkeypatch.setattr(run_diagnosis.SemanticMemoryRetriever, 'from_settings', factory)
    snapshot = tmp_path / 'frozen'; snapshot.mkdir()
    (snapshot / 'old.md').write_text('frozen source')

    async def problem(*args, **kwargs):
        kwargs['folder'].mkdir(parents=True, exist_ok=True)
        if use_memory:
            assert kwargs['memory'].retriever is retriever
            assert kwargs['memory'].path != snapshot
            usage.update(embedding_calls=1, embedding_texts=3, embedding_tokens=20)
        else:
            assert kwargs['memory'] is None
        return {'success': True}

    monkeypatch.setattr(run_diagnosis, 'run_problem', problem)
    out = tmp_path / 'out'
    asyncio.run(run_diagnosis.main('qwen', ['case'], 1, None, use_memory=use_memory,
                                   output_root=out, condition='Full', memory_snapshot=snapshot if use_memory else None))
    summary = json.loads((out / 'Full/batch_summary.json').read_text())
    if use_memory:
        factory.assert_called_once_with(settings, cache_dir=out / '_memory_rag_cache')
        audit = json.loads((out / 'Full/case/repeat1/memory_rag_usage.json').read_text())
        assert audit['embedding_calls'] == 1 and audit['embedding_tokens'] == 20
        assert summary['memory_retrieval']['method'] == 'rag_semantic_v1'
        retriever.close.assert_called_once()
    else:
        factory.assert_not_called()
        assert summary['memory_retrieval'] is None
    assert (snapshot / 'old.md').read_text() == 'frozen source'
