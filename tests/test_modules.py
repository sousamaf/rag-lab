import re
from unittest.mock import Mock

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


def window_payload(services, chunk_indexes, radius):
    """Executa a janela sobre trechos do MemoryStore: d1 = [a, b] e d2 = [c]."""
    services.settings.pipeline.sentence_radius = radius
    payload = Envelope(question="RAG").model_dump()
    payload["evidence"] = [
        Evidence(**services.store.chunks[i].model_dump()).model_dump() for i in chunk_indexes
    ]
    return SentenceWindow().run(payload, services)


def run_window(services, chunk_indexes, radius):
    return window_payload(services, chunk_indexes, radius)["evidence"]


def test_sentence_window_radius_zero_keeps_only_the_sentence(services):
    [item] = run_window(services, [0], radius=0)
    assert item["context_text"] == item["text"]


def test_sentence_window_large_radius_stays_in_document(services):
    [item] = run_window(services, [0], radius=10)
    assert item["context_text"] == "RAG recupera documentos relevantes. BM25 utiliza busca lexical."


def test_sentence_window_preserves_original_text(services):
    original = [chunk.text for chunk in services.store.chunks]
    evidence = run_window(services, [0, 1, 2], radius=1)
    assert [item["text"] for item in evidence] == original


@pytest.mark.xfail(
    strict=True,
    reason="Problema conhecido: janelas de sentenças vizinhas repetem texto no contexto.",
)
def test_sentence_window_neighbors_do_not_repeat_sentences(services):
    evidence = run_window(services, [0, 1], radius=1)
    sentences = [chunk.text for chunk in services.store.chunks[:2]]
    for sentence in sentences:
        assert sum(sentence in item["context_text"] for item in evidence) == 1


def test_sentence_window_metrics_count_overlap_only_in_same_document(services):
    payload = window_payload(services, [0, 1, 2], radius=1)
    metrics = payload["attributes"]["sentence_window"]
    assert metrics == {
        "radius": 1,
        "evidence_count": 3,
        "original_chars": sum(len(item["text"]) for item in payload["evidence"]),
        "window_chars": sum(len(item["context_text"]) for item in payload["evidence"]),
        "overlapping_pairs": 1,
        "merge_overlaps": False,
        "refill": False,
        "respect_paragraphs": False,
        "merged": {},
        "skipped": [],
    }
    assert metrics["window_chars"] > metrics["original_chars"]


def test_sentence_window_metrics_radius_zero_has_no_expansion(services):
    metrics = window_payload(services, [0, 1, 2], radius=0)["attributes"]["sentence_window"]
    assert metrics["window_chars"] == metrics["original_chars"]
    assert metrics["overlapping_pairs"] == 0


def test_sentence_window_metrics_consider_only_top_k(services):
    services.settings.pipeline.top_k = 1
    metrics = window_payload(services, [0, 1], radius=1)["attributes"]["sentence_window"]
    assert metrics["evidence_count"] == 1
    assert metrics["overlapping_pairs"] == 0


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


def run_bm25(services, *queries):
    payload = Envelope(question=queries[0], queries=list(queries)).model_dump()
    return BM25().run(payload, services)


def test_bm25_ranks_chunk_with_query_term_first(services):
    result = run_bm25(services, "busca lexical")
    ranking = result["retrieval"]["bm25"]
    assert [item["id"] for item in ranking] == ["b"]
    assert ranking[0]["scores"]["bm25"] == ranking[0]["score"] > 0


def test_bm25_multi_query_keeps_best_score_per_chunk(services):
    result = run_bm25(services, "RAG", "busca lexical")
    assert {item["id"] for item in result["retrieval"]["bm25"]} == {"a", "b"}


def test_bm25_respects_candidate_k(services):
    services.settings.pipeline.candidate_k = 1
    services.settings.pipeline.top_k = 1
    result = run_bm25(services, "RAG busca embeddings")
    assert len(result["retrieval"]["bm25"]) == 1


def bm25_with(services, **options):
    data = services.settings.model_dump()
    data["modules"]["bm25"].update(options)
    services.settings = type(services.settings).model_validate(data)


def test_bm25_defaults_are_reported_in_attributes(services):
    metrics = run_bm25(services, "RAG")["attributes"]["bm25"]
    assert (metrics["k1"], metrics["b"], metrics["idf"]) == (1.5, 0.75, "lucene")
    assert metrics["chunks"] == 3 and metrics["hits"] == 1


def test_bm25_parameters_change_scores(services):
    base = run_bm25(services, "RAG")["retrieval"]["bm25"][0]["score"]
    bm25_with(services, k1=3.0)
    assert run_bm25(services, "RAG")["retrieval"]["bm25"][0]["score"] != base


@pytest.mark.filterwarnings("error")
def test_bm25_k1_zero_counts_idf_once_per_query_term_occurrence(services):
    bm25_with(services, k1=0)
    _, lexical, _ = services.store.chunks
    lexical.text += " busca busca"

    ranking = run_bm25(services, "RAG busca busca fora_do_corpus")["retrieval"]["bm25"]

    assert [item["id"] for item in ranking] == ["b", "a"]
    assert ranking[0]["score"] == pytest.approx(2 * ranking[1]["score"])
    assert ranking[1]["score"] > 0


@pytest.mark.filterwarnings("error")
def test_bm25_b_one_keeps_valid_candidate_with_a_tokenless_chunk(services):
    bm25_with(services, b=1)
    services.settings.pipeline.top_k = services.settings.pipeline.candidate_k = 1
    services.store.chunks[2].text = "..."

    result = run_bm25(services, "busca")

    assert [item["id"] for item in result["retrieval"]["bm25"]] == ["b"]
    assert result["attributes"]["bm25"]["chunks"] == 3


def test_bm25_b_zero_disables_length_normalization(services):
    bm25_with(services, b=0.0)
    scores = {
        item["id"]: item["score"] for item in run_bm25(services, "RAG busca")["retrieval"]["bm25"]
    }
    assert scores["a"] == scores["b"]


def test_bm25_idf_variants_differ_and_lucene_stays_positive(services):
    services.store.chunks = services.store.chunks[:1]
    lucene = run_bm25(services, "RAG")["retrieval"]["bm25"]
    bm25_with(services, idf="okapi")
    okapi = run_bm25(services, "RAG")["retrieval"]["bm25"]
    assert lucene and lucene[0]["score"] > 0
    assert not okapi or okapi[0]["score"] != lucene[0]["score"]


def test_bm25_classic_idf_is_zero_for_term_in_every_document(services):
    services.store.chunks = services.store.chunks[:1]
    bm25_with(services, idf="classic")
    assert run_bm25(services, "RAG")["retrieval"]["bm25"] == []


def test_bm25_classic_idf_scores_rare_terms(services):
    bm25_with(services, idf="classic")
    ranking = run_bm25(services, "lexical")["retrieval"]["bm25"]
    assert [item["id"] for item in ranking] == ["b"]
    assert ranking[0]["score"] > 0


def common_word_chunks(services):
    from rag_lab.contracts import Chunk

    texts = [
        "de busca rara zebra",
        "de outra frase comum",
        "de mais uma frase",
        "de texto qualquer aqui",
    ]
    services.store.chunks = [
        Chunk(id=str(i), document_id="d", source="d.txt", position=i, text=t)
        for i, t in enumerate(texts)
    ]


def test_bm25_min_idf_zero_keeps_every_query_term(services):
    common_word_chunks(services)
    result = run_bm25(services, "de")
    assert len(result["retrieval"]["bm25"]) == 4
    assert result["attributes"]["bm25"]["termos_ignorados"] == 0


def test_bm25_min_idf_ignores_common_terms_but_keeps_rare_ones(services):
    common_word_chunks(services)
    bm25_with(services, min_idf=1.0)
    only_common = run_bm25(services, "de")
    assert only_common["retrieval"]["bm25"] == []
    assert only_common["attributes"]["bm25"]["termos_ignorados"] == 1
    mixed = run_bm25(services, "de zebra")
    assert [item["id"] for item in mixed["retrieval"]["bm25"]] == ["0"]
    assert mixed["attributes"]["bm25"]["min_idf"] == 1.0
    assert mixed["attributes"]["bm25"]["termos_ignorados"] == 1


def test_sentence_window_merge_sends_each_sentence_once(services):
    services.settings.sentence.merge_overlaps = True
    evidence = run_window(services, [0, 1], radius=1)
    assert [item["id"] for item in evidence] == ["a"]
    for chunk in services.store.chunks[:2]:
        assert evidence[0]["context_text"].count(chunk.text) == 1


def test_sentence_window_merge_keeps_documents_apart(services):
    services.settings.sentence.merge_overlaps = True
    payload = window_payload(services, [0, 2, 1], radius=1)
    assert [item["id"] for item in payload["evidence"]] == ["a", "c"]
    assert "Embeddings" not in payload["evidence"][0]["context_text"]
    assert payload["attributes"]["sentence_window"]["merged"] == {"a": ["b"]}


def test_sentence_window_empty_window_fails_visibly(services):
    services.store.window_chunks = Mock(return_value=[])
    with pytest.raises(RuntimeError, match="sem texto"):
        run_window(services, [0], radius=1)


# --- G9 · janela limitada ao parágrafo ----------------------------------------------
def paragraph_store(services):
    """d1: parágrafo 0 = posições 0-1; parágrafo 1 = posição 2."""
    from rag_lab.contracts import Chunk

    texts = ["Primeira do p0.", "Segunda do p0.", "Única do p1."]
    services.store.chunks = [
        Chunk(
            id=f"s{i}",
            document_id="d1",
            source="a.md",
            position=i,
            text=text,
            metadata={"paragraph": 0 if i < 2 else 1},
        )
        for i, text in enumerate(texts)
    ]
    services.settings.sentence.splitter = "sentence-v2"


def test_sentence_window_respect_paragraphs_stops_at_paragraph(services):
    paragraph_store(services)
    services.settings.sentence.respect_paragraphs = True
    evidence = run_window(services, [1, 2], radius=1)
    assert evidence[0]["context_text"] == "Primeira do p0. Segunda do p0."
    assert evidence[1]["context_text"] == "Única do p1."


def test_sentence_window_without_respect_crosses_paragraph(services):
    paragraph_store(services)
    [item] = run_window(services, [1], radius=1)
    assert item["context_text"] == "Primeira do p0. Segunda do p0. Única do p1."


def test_sentence_window_merge_does_not_join_paragraphs(services):
    paragraph_store(services)
    services.settings.sentence.respect_paragraphs = True
    services.settings.sentence.merge_overlaps = True
    payload = window_payload(services, [1, 2], radius=1)
    assert payload["attributes"]["sentence_window"]["merged"] == {}
    assert payload["attributes"]["sentence_window"]["overlapping_pairs"] == 0
    assert len(payload["evidence"]) == 2


def test_sentence_window_respect_paragraphs_without_metadata_fails_visibly(services):
    services.settings.sentence.respect_paragraphs = True
    with pytest.raises(RuntimeError, match="sentence-v2"):
        run_window(services, [0], radius=1)


def test_sentence_window_merge_is_transitive(services, monkeypatch):
    """Host que cresce ao absorver passa a cruzar janela criada antes: tudo vira uma janela.

    Ranking 0, 4, 2 com raio 1: [0-1] e [3-5] não se tocam; o 2 ([1-3]) cruza os dois.
    """
    from rag_lab.contracts import Chunk

    services.store.chunks = [
        Chunk(id=f"s{i}", document_id="d1", source="a.md", position=i, text=f"Frase {i}.")
        for i in range(6)
    ]
    services.settings.sentence.merge_overlaps = True
    read_window = Mock(wraps=services.store.window_chunks)
    monkeypatch.setattr(services.store, "window_chunks", read_window)
    payload = window_payload(services, [0, 4, 2], radius=1)
    read_window.assert_called_once_with("d1", 0, 5, paragraph=None)
    [item] = payload["evidence"]
    assert item["id"] == "s0"
    assert item["context_text"] == " ".join(f"Frase {i}." for i in range(6))
    assert payload["attributes"]["sentence_window"]["merged"] == {"s0": ["s2", "s4"]}


# Ranking da pergunta L01 do G9 (documento:posição), com top_k = 5 e raio 1.
L01_RANKING = [
    "01:6", "01:5", "01:4", "02:1", "01:8", "03:7",
    "02:2", "01:9", "05:5", "05:6", "01:2", "04:3",
]  # fmt: skip


def l01_payload(services, *, merge=True, refill=False, ranking=L01_RANKING, top_k=5):
    """Cinco documentos com 12 sentenças cada; evidências na ordem do ranking."""
    from rag_lab.contracts import Chunk

    services.store.chunks = [
        Chunk(
            id=f"{doc}:{pos}",
            document_id=doc,
            source=f"{doc}.md",
            position=pos,
            text=f"Frase {doc}:{pos}.",
        )
        for doc in ("01", "02", "03", "04", "05")
        for pos in range(12)
    ]
    chunks = {chunk.id: chunk for chunk in services.store.chunks}
    services.settings.pipeline.sentence_radius = 1
    services.settings.pipeline.top_k = top_k
    services.settings.sentence.merge_overlaps = merge
    services.settings.sentence.refill = refill
    payload = Envelope(question="RAG").model_dump()
    payload["evidence"] = [Evidence(**chunks[key].model_dump()).model_dump() for key in ranking]
    return SentenceWindow().run(payload, services)


def sentence_ids(text: str) -> list[str]:
    """ "Frase 01:3. Frase 01:4." -> ["01:3", "01:4"]."""
    return re.findall(r"Frase (\d+:\d+)\.", text)


def windows(payload) -> list[str]:
    """Recorte de cada evidência como "doc: início–fim", lido do context_text."""
    result = []
    for item in payload["evidence"]:
        positions = [int(s.split(":")[1]) for s in sentence_ids(item["context_text"])]
        result.append(f"{item['document_id']}: {min(positions)}–{max(positions)}")
    return result


def sentences_sent(payload, top_k=5) -> list[str]:
    """Frases que vão ao LLM (as top_k primeiras evidências), com repetições."""
    return [s for item in payload["evidence"][:top_k] for s in sentence_ids(item["context_text"])]


def test_sentence_window_merge_l01_without_refill_keeps_reference_sentences(services):
    merged = l01_payload(services, refill=False)
    assert windows(merged) == ["01: 3–9", "02: 0–2"]
    assert merged["attributes"]["sentence_window"]["skipped"] == []
    assert merged["attributes"]["sentence_window"]["refill"] is False

    # Mesmo conjunto de frases que a referência mandaria, mas sem repetição.
    reference = sentences_sent(l01_payload(services, merge=False))
    sent = sentences_sent(merged)
    assert len(reference) > len(set(reference))  # a referência repete frases
    assert len(sent) == len(set(sent))
    assert set(sent) == set(reference)


def test_sentence_window_merge_l01_with_refill_fills_slots_in_ranking_order(services):
    payload = l01_payload(services, refill=True)
    assert windows(payload) == ["01: 3–9", "02: 0–2", "03: 6–8", "05: 4–6", "04: 2–4"]
    metrics = payload["attributes"]["sentence_window"]
    assert metrics["refill"] is True
    # Pulados (não absorvidos): cruzam um recorte que já está no top_k.
    assert metrics["skipped"] == ["02:2", "01:9", "05:6", "01:2"]
    assert metrics["merged"] == {"01:6": ["01:5", "01:4", "01:8"]}


@pytest.mark.parametrize("refill", [False, True])
def test_sentence_window_merge_never_exceeds_top_k(services, refill):
    payload = l01_payload(services, refill=refill, top_k=3)
    assert len(payload["evidence"]) <= 3


@pytest.mark.parametrize("refill", [False, True])
def test_sentence_window_merge_never_joins_documents(services, refill):
    ranking = ["01:5", "02:5", "01:6", "02:6", "03:5"]
    payload = l01_payload(services, refill=refill, ranking=ranking)
    assert windows(payload) == ["01: 4–7", "02: 4–7", "03: 4–6"]
    for item in payload["evidence"]:
        documents = {s.split(":")[0] for s in sentence_ids(item["context_text"])}
        assert documents == {item["document_id"]}


def test_sentence_window_merge_bridge_within_top_k_becomes_one_window(services):
    # [0–2] e [4–6] não se tocam; o 3 ([2–4]) cruza os dois: os três viram um recorte.
    payload = l01_payload(services, ranking=["01:1", "01:5", "01:3", "02:1"])
    assert windows(payload) == ["01: 0–6", "02: 0–2"]
    assert payload["attributes"]["sentence_window"]["merged"] == {"01:1": ["01:3", "01:5"]}


def test_sentence_window_without_merge_keeps_every_candidate_unchanged(services):
    payload = l01_payload(services, merge=False)
    assert [item["id"] for item in payload["evidence"]] == L01_RANKING
    assert windows(payload)[:3] == ["01: 5–7", "01: 4–6", "01: 3–5"]
    metrics = payload["attributes"]["sentence_window"]
    assert metrics["merged"] == {} and metrics["skipped"] == []


def test_sentence_refill_requires_merge(config_data):
    config_data["sentence"] = {"merge_overlaps": False, "refill": True}
    with pytest.raises(ValueError, match="refill"):
        Settings.model_validate(config_data)
