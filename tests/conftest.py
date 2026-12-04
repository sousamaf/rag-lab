from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from rag_lab.config import Settings
from rag_lab.contracts import Chunk, Evidence
from rag_lab.modules.base import Services

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("RAG_TAG_CLASSIFIER", "llm")
    # Leitura pelo mesmo caminho de produção garante que o exemplo versionado seja válido.
    from rag_lab.config import load_settings

    return load_settings(ROOT / "config/lab.yaml")


@pytest.fixture
def config_data():
    return yaml.safe_load((ROOT / "config/lab.yaml").read_text())


class MemoryStore:
    def __init__(self):
        self.chunks = [
            Chunk(
                id="a",
                document_id="d1",
                source="a.txt",
                position=0,
                text="RAG recupera documentos relevantes.",
                metadata={"tags": ["dados-e-inteligencia-artificial"]},
            ),
            Chunk(
                id="b",
                document_id="d1",
                source="a.txt",
                position=1,
                text="BM25 utiliza busca lexical.",
            ),
            Chunk(
                id="c",
                document_id="d2",
                source="b.txt",
                position=0,
                text="Embeddings representam significados como vetores.",
            ),
        ]
        self.replaced = []

    def initialize(self):
        pass

    def all_chunks(self):
        return deepcopy(self.chunks)

    def search_vector(self, vector, key, limit):
        return [
            Evidence(**c.model_dump(), score=1 / (i + 1)) for i, c in enumerate(self.chunks[:limit])
        ]

    def window_chunks(self, document_id, start, end, *, paragraph=None):
        return sorted(
            (c.position, c.text)
            for c in self.chunks
            if c.document_id == document_id
            and start <= c.position <= end
            and (paragraph is None or c.metadata.get("paragraph") == paragraph)
        )

    def replace_document(self, chunks, vectors, key):
        self.replaced.append((chunks, vectors, key))


class FakeProviders:
    embedding_key = "test-model"

    def __init__(self):
        self.calls = []
        self.chat_json = Mock(return_value='{"tags": []}')

    def chat(self, system, user):
        self.calls.append((system, user))
        if "hipotético" in system:
            return "DOCUMENTO HIPOTÉTICO SEM FONTE"
        if "Reformule" in system or "Decomponha" in system:
            return "1. O que é RAG?\n2. Como documentos são recuperados?"
        return "RAG recupera documentos relevantes [1]."

    def embed(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]


@pytest.fixture
def services(settings):
    return Services(settings, MemoryStore(), FakeProviders())


def with_modules(settings, *enabled):
    data = settings.model_dump()
    for name in data["modules"]:
        data["modules"][name]["enabled"] = name in enabled
    return Settings.model_validate(data)
