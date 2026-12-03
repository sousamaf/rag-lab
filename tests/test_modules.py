import pytest
from conftest import with_modules

from rag_lab.config import Settings
from rag_lab.contracts import Envelope, Evidence
from rag_lab.modules.bm25 import BM25
from rag_lab.modules.decomposicao import Decomposicao, DecompositionError
from rag_lab.modules.hybrid import Hybrid
from rag_lab.modules.sentence import SentenceWindow
from rag_lab.modules.tfidf import TFIDF


def test_rrf_rewards_agreement_without_adding_raw_scores(services):
    chunks = services.store.all_chunks()
    a = Evidence(**chunks[0].model_dump(), score=1000, scores={"bm25": 1000}).model_dump()
    b = Evidence(**chunks[1].model_dump(), score=1, scores={"bm25": 1}).model_dump()
    c = Evidence(**chunks[1].model_dump(), score=0.9, scores={"embedding": 0.9}).model_dump()
    payload = Envelope(question="RAG").model_dump()
    payload["retrieval"] = {"bm25": [a, b], "embedding": [c]}
    result = Hybrid().run(payload, services)
    assert result["evidence"][0]["id"] == "b"
    assert result["evidence"][0]["score"] == pytest.approx(1 / 62 + 1 / 61)
    assert result["evidence"][0]["scores"] == {
        "bm25": 1,
        "embedding": 0.9,
        "hybrid": pytest.approx(1 / 62 + 1 / 61),
    }


def test_sentence_window_keeps_document_boundary(services):
    item = Evidence(**services.store.chunks[0].model_dump()).model_dump()
    payload = Envelope(question="RAG").model_dump()
    payload["evidence"] = [item]
    result = SentenceWindow().run(payload, services)
    assert "BM25" in result["evidence"][0]["context_text"]
    assert "Embeddings" not in result["evidence"][0]["context_text"]


@pytest.mark.parametrize("module", [TFIDF, BM25])
def test_lexical_empty_and_unmatched_queries(module, services):
    payload = Envelope(question="xyz", queries=["xyz"]).model_dump()
    result = module().run(payload, services)
    assert not any(result["retrieval"].values())
    services.store.chunks = []
    assert not any(module().run(payload, services)["retrieval"].values())


def test_bm25_single_document_still_finds_term(services):
    services.store.chunks = services.store.chunks[:1]
    payload = Envelope(question="RAG", queries=["RAG"]).model_dump()
    result = BM25().run(payload, services)
    assert result["retrieval"]["bm25"][0]["score"] > 0


def with_decomposicao(settings, **options):
    data = with_modules(settings, "decomposicao").model_dump()
    data["modules"]["decomposicao"].update(options)
    return Settings.model_validate(data)


def decompose(services, question="Pergunta composta?", **options):
    services.settings = with_decomposicao(services.settings, **options)
    payload = Envelope(question=question, queries=[question]).model_dump()
    return Decomposicao().run(payload, services)


def test_decomposicao_reference_keeps_original_first_without_duplicates(services):
    reply = "\n".join(["1. A?", "- B?", "A?", "", "3. D?", "4. E?"])
    services.providers.chat = lambda system, user: reply
    result = decompose(services)
    assert result["queries"] == ["Pergunta composta?", "A?", "B?"]
    telemetry = result["attributes"]["decomposicao"]
    assert telemetry["estrategia"] == "reference"
    assert telemetry["composta"] is None
    assert (telemetry["adicionadas"], telemetry["descartadas"]) == (2, 3)


def test_decomposicao_default_reproduces_reference_prompt(services):
    result = decompose(services)
    assert result["queries"][1:] == ["O que é RAG?", "Como documentos são recuperados?"]
    assert "Decomponha a pergunta em até 3" in services.providers.calls[0][0]
    services.providers.chat_json.assert_not_called()


def test_decomposicao_structured_uses_schema_with_limit(services):
    services.providers.chat_json.return_value = (
        '{"composta": true, "subperguntas": ["Qual o prazo?", "Como pedir a bolsa?"]}'
    )
    result = decompose(services, strategy="structured")
    assert result["queries"] == ["Pergunta composta?", "Qual o prazo?", "Como pedir a bolsa?"]
    schema = services.providers.chat_json.call_args.kwargs["schema"]
    assert schema["properties"]["subperguntas"]["maxItems"] == 3
    assert result["attributes"]["decomposicao"]["composta"] is True
    assert services.providers.calls == []


def test_decomposicao_structured_limits_and_counts_discarded(services):
    services.providers.chat_json.return_value = (
        '{"composta": true, "subperguntas": ["A?", "B?", "C?", "D?", "A?"]}'
    )
    result = decompose(services, strategy="structured")
    assert len(result["queries"]) == 4
    telemetry = result["attributes"]["decomposicao"]
    assert (telemetry["adicionadas"], telemetry["descartadas"]) == (3, 2)


def test_decomposicao_skip_simple_adds_nothing_for_simple_question(services):
    services.providers.chat_json.return_value = '{"composta": false, "subperguntas": ["X?"]}'
    result = decompose(services, strategy="structured", skip_simple=True)
    assert result["queries"] == ["Pergunta composta?"]
    telemetry = result["attributes"]["decomposicao"]
    assert (telemetry["composta"], telemetry["adicionadas"]) == (False, 0)


def test_decomposicao_without_skip_simple_still_adds_subquestions(services):
    services.providers.chat_json.return_value = '{"composta": false, "subperguntas": ["X?"]}'
    result = decompose(services, strategy="structured")
    assert result["queries"] == ["Pergunta composta?", "X?"]


@pytest.mark.parametrize(
    "reply",
    [
        "não é json",
        "{}",
        '{"composta": true}',
        '{"composta": "sim", "subperguntas": []}',
        '{"composta": true, "subperguntas": [], "extra": 1}',
    ],
)
def test_decomposicao_structured_invalid_reply_is_visible_error(services, reply):
    services.providers.chat_json.return_value = reply
    with pytest.raises(DecompositionError):
        decompose(services, strategy="structured")
