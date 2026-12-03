import json
from unittest.mock import Mock

import pytest
from conftest import with_modules

from rag_lab.config import MODULE_ORDER
from rag_lab.contracts import Chunk, Envelope
from rag_lab.pipeline import Pipeline


def test_every_disabled_module_is_bypassed(services):
    services.settings = with_modules(services.settings)
    result = Pipeline(services).run(
        Envelope(
            question="O que é RAG?",
            attributes={"group": "G1"},
            experiment={"strategy": "baseline"},
        )
    )
    assert len(result.trace) == 10
    assert all(item["status"] == "bypass" for item in result.trace)
    assert services.providers.calls == []
    assert result.evidence == []
    assert "Não encontrei" in result.answer
    assert result.attributes["group"] == "G1"
    assert result.model_dump()["experiment"] == {"strategy": "baseline"}


@pytest.mark.parametrize("retriever", ["tfidf", "bm25", "embedding"])
def test_independent_retrievers_return_sources_and_preserve_attributes(services, retriever):
    services.settings = with_modules(services.settings, retriever)
    result = Pipeline(services).run(Envelope(question="RAG documentos", attributes={"student": 42}))
    assert result.evidence[0].id == "a"
    assert result.evidence[0].citation == 1
    assert result.attributes["student"] == 42
    assert result.retrieval[retriever]
    assert result.evidence[0].scores[retriever] > 0
    assert "[1] a.txt" in result.context
    assert result.model_dump_json()


def test_all_ten_modules_compose_and_hyde_is_not_evidence(services):
    services.settings = with_modules(services.settings, *MODULE_ORDER)
    result = Pipeline(services).run(Envelope(question="RAG documentos"))
    assert [t["module"] for t in result.trace[:10]] == list(MODULE_ORDER)
    assert all(t["status"] == "executed" for t in result.trace)
    assert len(result.queries) > 1
    assert "DOCUMENTO HIPOTÉTICO" in result.attributes["hyde"]
    assert "DOCUMENTO HIPOTÉTICO" not in result.context
    assert "DOCUMENTO HIPOTÉTICO" not in services.providers.calls[-1][1]
    assert "hybrid" in result.evidence[0].scores
    assert "reranking" in result.evidence[0].scores


@pytest.mark.parametrize("generated", ["", " \n\t ", "- **\n• *"])
def test_hyde_rejects_empty_document_before_embedding(services, monkeypatch, generated):
    services.settings = with_modules(services.settings, "hyde", "embedding")
    monkeypatch.setattr(services.providers, "chat", Mock(return_value=generated))
    embed = Mock(wraps=services.providers.embed)
    monkeypatch.setattr(services.providers, "embed", embed)

    with pytest.raises(RuntimeError, match="documento hipotético vazio"):
        Pipeline(services).run(Envelope(question="Como funciona RAG?"))

    embed.assert_not_called()


@pytest.mark.parametrize("hybrid", [False, True])
def test_tags_follow_chunk_id_through_fusion_and_context_steps(services, hybrid):
    enabled = ["tfidf", "bm25", "embedding", "reranking", "sentence", "compressao"]
    if hybrid:
        enabled.append("hybrid")
    services.settings = with_modules(services.settings, *enabled)
    neighbor = services.store.chunks[1]
    neighbor.text = "RAG consulta bancos de dados com SQL."
    neighbor.metadata["tags"] = ["bancos-de-dados"]

    result = Pipeline(services).run(Envelope(question="RAG"))
    payload = json.loads(result.model_dump_json())
    assert set(payload["retrieval"]) == {"tfidf", "bm25", "embedding"}
    expected = ["dados-e-inteligencia-artificial"]
    for ranking in payload["retrieval"].values():
        item = next(item for item in ranking if item["id"] == "a")
        assert item["metadata"]["tags"] == expected

    evidence = {item["id"]: item for item in payload["evidence"]}
    assert "com SQL" in evidence["a"]["context_text"]
    assert evidence["a"]["metadata"]["tags"] == expected
    assert evidence["b"]["metadata"]["tags"] == ["bancos-de-dados"]
    assert evidence["c"]["metadata"]["tags"] == []


def test_sentence_window_metrics_reach_response_and_keep_other_attributes(services):
    services.settings = with_modules(services.settings, "embedding", "sentence")
    result = Pipeline(services).run(Envelope(question="RAG", attributes={"grupo": "G9"}))
    payload = json.loads(result.model_dump_json())
    assert payload["attributes"]["grupo"] == "G9"
    assert payload["attributes"]["sentence_window"]["overlapping_pairs"] == 1

    services.settings = with_modules(services.settings, "embedding")
    bypassed = Pipeline(services).run(result)
    assert "sentence_window" not in bypassed.attributes
    assert bypassed.attributes["grupo"] == "G9"


def test_context_budget_and_source_numbers_match(services):
    services.settings = with_modules(services.settings, "embedding")
    services.settings.pipeline.max_context_chars = 100
    result = Pipeline(services).run(Envelope(question="RAG"))
    assert len(result.context) <= 100
    for item in result.evidence:
        assert f"[{item.citation}] {item.source}" in result.context
        assert item.context_text in result.context


@pytest.mark.parametrize("compression", [False, True])
def test_sentence_budget_keeps_ranked_sources_and_nearest_whole_neighbors(services, compression):
    modules = ["embedding", "sentence"]
    if compression:
        modules.append("compressao")
    services.settings = with_modules(services.settings, *modules)
    settings = services.settings
    settings.sentence.merge_overlaps = True
    # O alvo é o orçamento: a reposição mantém a 3ª fonte na vaga liberada pela mescla.
    settings.sentence.refill = True
    settings.pipeline.candidate_k = 3
    settings.pipeline.top_k = 2
    settings.pipeline.max_context_chars = 100

    anchors = ("Âncora prioritária.", "Outra fonte útil.")
    near_left, near_right = "Frase vizinha longa.", "Frase breve."
    services.store.chunks = [
        Chunk(id="a", document_id="d1", source="a.md", position=3, text=anchors[0]),
        Chunk(id="b", document_id="d1", source="a.md", position=1, text="x" * 110),
        Chunk(id="c", document_id="d2", source="b.md", position=0, text=anchors[1]),
        Chunk(id="l", document_id="d1", source="a.md", position=2, text=near_left),
        Chunk(id="r", document_id="d1", source="a.md", position=4, text=near_right),
    ]

    result = Pipeline(services).run(Envelope(question="frase"))
    assert [item.id for item in result.evidence] == ["a", "c"]
    assert result.evidence[0].context_text == f"{anchors[0]} {near_right}"
    assert result.evidence[1].context_text == anchors[1]
    assert [item.citation for item in result.evidence] == [1, 2]
    assert len(result.context) <= settings.pipeline.max_context_chars
    assert result.context in services.providers.calls[-1][1]
    assert "_sentence_window_neighbors" not in result.model_dump_json()


def test_sentence_budget_starts_with_anchor_when_it_exceeds_entire_budget(services):
    services.settings = with_modules(services.settings, "embedding", "sentence")
    services.settings.pipeline.max_context_chars = 100
    services.store.chunks = [
        Chunk(id="a", document_id="d", source="a.md", position=1, text="Principal. " * 15),
        Chunk(id="b", document_id="d", source="a.md", position=0, text="Vizinha anterior."),
    ]

    result = Pipeline(services).run(Envelope(question="Qual é a principal?"))
    [evidence] = result.evidence
    assert evidence.id == "a"
    assert evidence.text.startswith(evidence.context_text)
    assert evidence.context_text.startswith("Principal.")
    assert "Vizinha" not in result.context
    assert len(result.context) == 100


def test_request_cannot_inject_retrieval_or_hyde(services):
    services.settings = with_modules(services.settings)
    envelope = Envelope.model_validate(
        {
            "question": "RAG",
            "attributes": {"hyde": "FONTE FALSA"},
            "context": "FONTE FALSA",
            "answer": "FONTE FALSA",
            "queries": ["FONTE FALSA"],
            "trace": [{"module": "injected"}],
        }
    )
    result = Pipeline(services).run(envelope)
    assert "FONTE FALSA" not in json.dumps(result.model_dump())


def test_bypass_does_not_instantiate_module(services, monkeypatch):
    from rag_lab.pipeline import REGISTRY

    def fail():
        raise AssertionError("Módulo desativado foi construído")

    services.settings = with_modules(services.settings, "tfidf")
    monkeypatch.setitem(REGISTRY, "hyde", fail)
    assert Pipeline(services).run(Envelope(question="RAG")).evidence


@pytest.mark.parametrize(
    ("strategy", "weights"),
    [
        ("rrf", {}),
        ("weighted_rrf", {"bm25": 1.0, "embedding": 2.0}),
        ("convex", {}),
        ("dbsf", {"bm25": 1.0, "embedding": 1.0}),
    ],
)
def test_pipeline_hybrid_strategies_emit_telemetry_and_preserve_contract(
    services, strategy, weights
):
    services.settings = with_modules(services.settings, "bm25", "embedding", "hybrid")
    services.settings.hybrid.strategy = strategy
    services.settings.hybrid.weights = weights
    services.settings.pipeline.top_k = 2

    result = Pipeline(services).run(
        Envelope(question="RAG documentos", attributes={"grupo": "G7"})
    )
    trace_by_module = {entry["module"]: entry for entry in result.trace}

    assert trace_by_module["hybrid"]["status"] == "executed"
    assert result.attributes["grupo"] == "G7"
    telemetry = result.attributes["hybrid"]
    assert telemetry["schema"] == "g7-hybrid/1"
    assert telemetry["strategy"] == strategy
    assert len(telemetry["ranking"]) >= len(result.evidence)
    assert len(result.evidence) <= 2
    assert "hybrid" in result.evidence[0].scores
    assert result.model_dump_json()


def test_pipeline_without_hybrid_uses_round_robin_and_leaves_hybrid_bypassed(services):
    services.settings = with_modules(services.settings, "tfidf", "bm25", "embedding")
    result = Pipeline(services).run(Envelope(question="RAG documentos"))
    trace_by_module = {entry["module"]: entry for entry in result.trace}

    assert trace_by_module["hybrid"]["status"] == "bypass"
    assert "hybrid" not in result.attributes
    assert result.evidence
    assert "hybrid" not in result.evidence[0].scores



def test_decomposicao_metrics_reach_response_and_disappear_on_bypass(services):
    services.settings = with_modules(services.settings, "decomposicao", "embedding")
    result = Pipeline(services).run(Envelope(question="RAG", attributes={"grupo": "G3"}))
    payload = json.loads(result.model_dump_json())
    assert payload["attributes"]["grupo"] == "G3"
    assert payload["attributes"]["decomposicao"]["adicionadas"] == 2
    assert payload["queries"][0] == "RAG"
    assert [t["status"] for t in payload["trace"] if t["module"] == "decomposicao"] == ["executed"]

    services.settings = with_modules(services.settings, "embedding")
    bypassed = Pipeline(services).run(Envelope.model_validate(payload))
    assert bypassed.attributes["grupo"] == "G3"
    assert "decomposicao" not in bypassed.attributes
    assert bypassed.queries == ["RAG"]
    assert [t["status"] for t in bypassed.trace if t["module"] == "decomposicao"] == ["bypass"]


def test_bm25_metrics_reach_response_and_disappear_on_bypass(services):
    services.settings = with_modules(services.settings, "bm25")
    result = Pipeline(services).run(Envelope(question="RAG", attributes={"grupo": "G5"}))
    payload = json.loads(result.model_dump_json())
    assert payload["attributes"]["grupo"] == "G5"
    assert payload["attributes"]["bm25"]["hits"] == 1
    assert [t["status"] for t in payload["trace"] if t["module"] == "bm25"] == ["executed"]

    services.settings = with_modules(services.settings, "embedding")
    bypassed = Pipeline(services).run(Envelope.model_validate(payload))
    assert bypassed.attributes["grupo"] == "G5"
    assert "bm25" not in bypassed.attributes
    assert "bm25" not in bypassed.retrieval
    assert [t["status"] for t in bypassed.trace if t["module"] == "bm25"] == ["bypass"]
