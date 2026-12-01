"""Testes do módulo Embedding (G6): prefixo de consulta, HyDE, telemetria e baseline."""

import pytest
from conftest import FakeProviders, MemoryStore, with_modules

from rag_lab.contracts import Envelope
from rag_lab.modules.base import Services
from rag_lab.modules.embedding import Embedding, prefixed_queries
from rag_lab.pipeline import Pipeline

PREFIX = "task: search result | query: "


class RecordingProviders(FakeProviders):
    def __init__(self):
        super().__init__()
        self.embedded = []

    def embed(self, texts):
        self.embedded.append(list(texts))
        return super().embed(texts)


class RecordingStore(MemoryStore):
    def __init__(self):
        super().__init__()
        self.searches = []

    def search_vector(self, vector, key, limit):
        self.searches.append((key, limit))
        return super().search_vector(vector, key, limit)


def make_services(settings, prefix=""):
    data = settings.model_dump()
    data["embedding"] = {"query_prefix": prefix}
    configured = type(settings).model_validate(data)
    return Services(configured, RecordingStore(), RecordingProviders())


def payload_for(*queries, hyde=None):
    payload = Envelope(question=queries[0], queries=list(queries)).model_dump(mode="json")
    if hyde is not None:
        payload["attributes"]["hyde"] = hyde
    return payload


def test_prefixed_queries_keeps_original_list():
    queries = ["O que é RAG?"]
    assert prefixed_queries(queries, PREFIX) == [PREFIX + "O que é RAG?"]
    assert prefixed_queries(queries, "") == queries
    assert prefixed_queries(queries, "") is not queries
    assert queries == ["O que é RAG?"]


def test_default_is_baseline_without_prefix(settings):
    services = make_services(settings)
    result = Embedding().run(payload_for("O que é RAG?"), services)
    assert services.providers.embedded == [["O que é RAG?"]]
    assert result["attributes"]["embedding"]["query_prefix"] == ""


def test_query_prefix_applied_only_to_embedded_texts(settings):
    services = make_services(settings, PREFIX)
    payload = payload_for("O que é RAG?", "Como documentos são recuperados?")
    result = Embedding().run(payload, services)
    assert services.providers.embedded == [
        [PREFIX + "O que é RAG?", PREFIX + "Como documentos são recuperados?"]
    ]
    # Pergunta e consultas do envelope continuam intactas para os demais módulos.
    assert result["question"] == "O que é RAG?"
    assert result["queries"] == ["O que é RAG?", "Como documentos são recuperados?"]


def test_hyde_document_is_not_prefixed(settings):
    services = make_services(settings, PREFIX)
    payload = payload_for("O que é RAG?", hyde="RAG combina busca e geração.")
    result = Embedding().run(payload, services)
    assert services.providers.embedded == [
        [PREFIX + "O que é RAG?", "RAG combina busca e geração."]
    ]
    assert result["attributes"]["hyde"] == "RAG combina busca e geração."
    assert result["attributes"]["embedding"] == {
        "query_prefix": PREFIX,
        "queries": 1,
        "hyde_included": True,
        "embedded_texts": 2,
    }


def test_prefix_keeps_embedding_key_and_candidate_limit(settings):
    services = make_services(settings, PREFIX)
    Embedding().run(payload_for("O que é RAG?", "Como funciona?"), services)
    limit = services.settings.pipeline.candidate_k
    assert services.store.searches == [("test-model", limit), ("test-model", limit)]


def test_ranking_contract_is_preserved(settings):
    baseline = Embedding().run(payload_for("O que é RAG?"), make_services(settings))
    prefixed = Embedding().run(payload_for("O que é RAG?"), make_services(settings, PREFIX))
    for result in (baseline, prefixed):
        ranking = result["retrieval"]["embedding"]
        assert [item["id"] for item in ranking] == ["a", "b", "c"]
        assert all(item["scores"]["embedding"] == item["score"] for item in ranking)
    assert baseline["retrieval"] == prefixed["retrieval"]


def test_other_attributes_are_preserved(settings):
    payload = payload_for("O que é RAG?")
    payload["attributes"]["grupo"] = "G6"
    result = Embedding().run(payload, make_services(settings, PREFIX))
    assert result["attributes"]["grupo"] == "G6"


@pytest.mark.parametrize("enabled", [True, False])
def test_pipeline_activation_and_bypass(settings, enabled):
    active = ("embedding",) if enabled else ()
    configured = with_modules(settings, *active)
    services = make_services(configured, PREFIX)
    result = Pipeline(services).run(Envelope(question="O que é RAG?")).model_dump()
    step = next(item for item in result["trace"] if item["module"] == "embedding")
    assert step["status"] == ("executed" if enabled else "bypass")
    if enabled:
        assert services.providers.embedded == [[PREFIX + "O que é RAG?"]]
        assert result["attributes"]["embedding"]["query_prefix"] == PREFIX
        assert result["evidence"]
    else:
        assert services.providers.embedded == []
        assert "embedding" not in result["attributes"]
