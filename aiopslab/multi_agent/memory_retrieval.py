"""Semantic RAG recall over confirmed incidents, without indexing their root-cause labels."""

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path

from openai import OpenAI


DEFAULT_MODEL = 'text-embedding-v4'
DEFAULT_BASE_URL = 'https://dashscope.aliyuncs.com/compatible-mode/v1'
CHUNK_CHARS = 4000
OBSERVATION_CHARS = 1200
REPRESENTATION = 'incident-observations-v1'


def evidence_chunks(context, services, observations):
    """Bounded manifestation passages, each mapped back to its incident's observations."""
    identities = {str(context.get(k, '')) for k in ('application', 'application_name', 'namespace')}
    identities.update(services)

    def scrub(value):
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
        for name in sorted(identities, key=len, reverse=True):
            if name:
                text = re.sub(r'(?<!\w)' + re.escape(name) + r'(?!\w)', '<resource>', text, flags=re.I)
        return re.sub(r'\s+', ' ', text).strip()

    symptom = scrub(str(context.get('symptom', '')))[:500]
    prefix = 'Failure manifestation: ' + symptom + '\nObserved evidence:\n'
    chunks, entries, seen, size = [], [], set(), len(prefix)
    for eid, node in observations.items():
        value = scrub(node.get('value', ''))[:OBSERVATION_CHARS]
        if not value or value in seen:
            continue
        seen.add(value)
        if entries and size + len(value) + 1 > CHUNK_CHARS:
            chunks.append({'text': prefix + '\n'.join(v for _, v in entries),
                           'evidence_ids': [k for k, _ in entries]})
            entries, size = [], len(prefix)
        entries.append((eid, value))
        size += len(value) + 1
    if entries or not chunks:
        chunks.append({'text': prefix + '\n'.join(v for _, v in entries),
                       'evidence_ids': [k for k, _ in entries]})
    return chunks


def _unit(vector):
    if not isinstance(vector, list) or not vector or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in vector):
        raise ValueError('Embedding must be a nonempty array of finite numbers')
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError('Embedding must have a finite nonzero norm')
    return [v / norm for v in vector]


class OpenAIEmbeddingEncoder:
    """Dedicated embedding endpoint; credentials never enter retrieval logs or caches."""

    def __init__(self, *, api_key, base_url=DEFAULT_BASE_URL, model=DEFAULT_MODEL):
        if not api_key or api_key.lower().startswith(('your_', 'your-')):
            raise ValueError('RAG requires MEMORY_EMBEDDING_API_KEY or DASHSCOPE_API_KEY')
        self.model, self.base_url = model, base_url.rstrip('/')
        self.identity = self.base_url + '/' + self.model
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=30, max_retries=1)
        self.calls = self.texts = self.tokens = 0

    def encode(self, texts):
        vectors = []
        for start in range(0, len(texts), 10):
            batch = texts[start:start + 10]
            self.calls += 1
            self.texts += len(batch)
            response = self.client.embeddings.create(model=self.model, input=batch, encoding_format='float')
            self.tokens += response.usage.total_tokens if response.usage else 0
            rows = sorted(response.data, key=lambda row: row.index)
            if [row.index for row in rows] != list(range(len(batch))):
                raise ValueError('Embedding response must contain each input index exactly once')
            vectors.extend(row.embedding for row in rows)
        return vectors

    def close(self):
        self.client.close()


class SemanticMemoryRetriever:
    """Cache embeddings and aggregate passage cosine similarity into incident-level recall."""

    def __init__(self, encoder, *, cache_dir=None):
        self.encoder = encoder
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache = {}
        self._dimension = None

    @classmethod
    def from_settings(cls, settings=None, *, cache_dir=None):
        values = {**(settings or {}), **os.environ}
        encoder = OpenAIEmbeddingEncoder(
            api_key=values.get('MEMORY_EMBEDDING_API_KEY') or values.get('DASHSCOPE_API_KEY'),
            base_url=values.get('MEMORY_EMBEDDING_BASE_URL') or DEFAULT_BASE_URL,
            model=values.get('MEMORY_EMBEDDING_MODEL') or DEFAULT_MODEL)
        return cls(encoder, cache_dir=cache_dir)

    def metadata(self):
        return {'method': 'rag_semantic_v1', 'model': self.encoder.model,
                'base_url': self.encoder.base_url, 'representation': REPRESENTATION,
                'chunk_chars': CHUNK_CHARS, 'observation_chars': OBSERVATION_CHARS,
                'embedding_calls': getattr(self.encoder, 'calls', 0),
                'embedding_texts': getattr(self.encoder, 'texts', 0),
                'embedding_tokens': getattr(self.encoder, 'tokens', 0)}

    def close(self):
        self.encoder.close()

    def _validate(self, vector):
        normalized = _unit(vector)
        if self._dimension is not None and len(normalized) != self._dimension:
            raise ValueError('Embedding dimensions changed within one retrieval index')
        self._dimension = len(normalized)
        return normalized

    def _vectors(self, texts):
        keys = [hashlib.sha256((REPRESENTATION + '\n' + self.encoder.identity + '\n' + text).encode()).hexdigest()
                for text in texts]
        missing = {}
        for key, text in zip(keys, texts):
            if key in self._cache:
                continue
            file = self.cache_dir / (key + '.json') if self.cache_dir else None
            if file and file.is_file():
                try:
                    self._cache[key] = self._validate(json.loads(file.read_text()))
                    continue
                except (ValueError, TypeError):
                    pass  # A corrupt cache entry is re-encoded, never used as a lexical fallback.
            missing[key] = text
        if missing:
            encoded = self.encoder.encode(list(missing.values()))
            if len(encoded) != len(missing):
                raise ValueError('Embedding encoder returned a different number of vectors')
            normalized = [self._validate(v) for v in encoded]
            for key, vector in zip(missing, normalized):
                self._cache[key] = vector
                if self.cache_dir:
                    with tempfile.NamedTemporaryFile(mode='w', dir=self.cache_dir, delete=False) as handle:
                        json.dump(vector, handle, allow_nan=False)
                        temporary = handle.name
                    os.replace(temporary, self.cache_dir / (key + '.json'))
        return [self._cache[key] for key in keys]

    def score(self, *, context, services, observations, records):
        """Return one relevance score and ranked observation IDs per eligible incident."""
        if not records:
            return []
        queries = evidence_chunks(context, services, observations)
        passages = [evidence_chunks(r['context'], r['services'], r.get('observed_evidence', {})) for r in records]
        texts = [q['text'] for q in queries] + [p['text'] for group in passages for p in group]
        vectors = self._vectors(texts)
        q_vectors, offset = vectors[:len(queries)], len(queries)
        scores = []
        for group in passages:
            ranked = []
            for passage, vector in zip(group, vectors[offset:offset + len(group)]):
                similarity = max(sum(a * b for a, b in zip(q, vector)) for q in q_vectors)
                ranked.append((min(1.0, max(-1.0, similarity)), passage['evidence_ids']))
            offset += len(group)
            ranked.sort(key=lambda item: item[0], reverse=True)
            ids = list(dict.fromkeys(eid for _, evidence_ids in ranked for eid in evidence_ids))
            scores.append({'symptom_similarity': ranked[0][0], 'observation_ids': ids,
                           'method': 'rag_semantic_v1', 'embedding_model': self.encoder.model,
                           'passage_count': len(group)})
        return scores
