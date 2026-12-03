"""Testes offline do experimento do G2 (experiments/g2/rodar.py): sem banco e sem Ollama."""

import importlib.util
import math
import sys

import pytest
from conftest import ROOT, FakeProviders

from rag_lab.config import load_settings
from rag_lab.modules.base import Services

SPEC = importlib.util.spec_from_file_location("g2_rodar", ROOT / "experiments/g2/rodar.py")
rodar = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = rodar  # necessário para @dataclass em módulo carregado por caminho
SPEC.loader.exec_module(rodar)

KS = (1, 3, 5, 10)


def chunk(source, text, position=0, score=0.5):
    return {"source": source, "text": text, "position": position, "score": score}


def snippet(text, essencial=True, fonte="a.md"):
    return {"fonte": fonte, "trecho": text, "essencial": essencial}


def test_configs_differ_only_by_hyde_switch():
    b0 = load_settings(rodar.DEFAULT_B0)
    h1 = load_settings(rodar.DEFAULT_H1)
    rodar.check_configs(b0, h1)  # não levanta
    with pytest.raises(SystemExit):
        rodar.check_configs(h1, b0)


def test_recall_ignores_position_but_graded_ndcg_does_not():
    snippets = [snippet("fato um"), snippet("fato dois")]
    top = [chunk("a.md", "fato um"), chunk("a.md", "fato dois")] + [chunk("a.md", "x")] * 3
    late = [chunk("a.md", "x")] * 3 + [chunk("a.md", "fato um"), chunk("a.md", "fato dois")]
    m_top = rodar.ranking_metrics(top, snippets, KS)
    m_late = rodar.ranking_metrics(late, snippets, KS)
    assert m_top["recall@5"] == m_late["recall@5"] == 1.0
    assert m_top["ndcg@5"] == pytest.approx(1.0)
    expected = (2 / math.log2(5) + 2 / math.log2(6)) / (2 / math.log2(2) + 2 / math.log2(3))
    assert m_late["ndcg@5"] == pytest.approx(expected)


def test_graded_ndcg_weights_essential_snippets_more():
    snippets = [snippet("essencial"), snippet("apoio", essencial=False)]
    essential_first = [chunk("a.md", "essencial"), chunk("a.md", "apoio")]
    support_first = [chunk("a.md", "apoio"), chunk("a.md", "essencial")]
    a = rodar.ranking_metrics(essential_first, snippets, KS)
    b = rodar.ranking_metrics(support_first, snippets, KS)
    assert a["recall@5"] == b["recall@5"] == 1.0
    assert a["ndcg@5"] == pytest.approx(1.0)
    assert b["ndcg@5"] < a["ndcg@5"]


def test_metrics_without_match_and_source_check():
    metrics = rodar.ranking_metrics([chunk("b.md", "fato um")], [snippet("fato um")], KS)
    assert metrics["first_rank"] is None and metrics["mrr"] == 0.0
    assert all(metrics[f"recall@{k}"] == 0.0 and metrics[f"ndcg@{k}"] == 0.0 for k in KS)


def test_generation_is_stubbed_but_hyde_reaches_the_llm():
    inner = FakeProviders()
    providers = rodar.ExperimentProviders(inner)
    assert providers.chat(rodar.GENERATION_PREFIX + " ...", "x") == rodar.GENERATION_STUB
    assert providers.chat("Escreva um parágrafo curto", "x") != rodar.GENERATION_STUB
    providers.embed(["a", "b"])
    assert providers.calls == {"hyde_chat": 1, "generation_stub": 1, "embed_texts": 2}
    assert providers.embedding_key == inner.embedding_key


def test_hyde_share_counts_chunks_whose_score_came_from_the_document():
    h1 = [chunk("a.md", "", 0, 0.9), chunk("a.md", "", 1, 0.8), chunk("b.md", "", 0, 0.7)]
    hdoc = [chunk("a.md", "", 0, 0.9), chunk("b.md", "", 0, 0.6)]
    assert rodar.hyde_share_in_top(h1, hdoc, 5) == pytest.approx(1 / 3)


def test_run_question_uses_pipeline_and_records_ablation(services):
    gold = rodar.load_gold(ROOT / "experiments/g7/perguntas_gabarito.yaml")
    question = gold[0]
    for path, status in ((rodar.DEFAULT_B0, "bypass"), (rodar.DEFAULT_H1, "executed")):
        settings = load_settings(path)
        providers = rodar.ExperimentProviders(services.providers)
        record, ranking = rodar.run_question(
            "X", 1, question, Services(settings, services.store, providers), KS
        )
        assert record["hyde_status"] == status
        assert providers.calls["generation_stub"] <= 1
        assert (record["hyde_document"] is not None) == (status == "executed")
        assert "recall@5" in record and "ndcg@5" in record


def test_reading_changes_detects_divergent_signals():
    base = {"variant": "B0", "repeat": 1, "id": "Q", "responder": True}
    other = {**base, "variant": "H1"}
    records = [
        {**base, "recall@5": 1.0, "ndcg@5": 0.9},
        {**other, "recall@5": 1.0, "ndcg@5": 0.7},
    ]
    assert rodar.reading_changes(records, "B0", "H1") == [
        {"id": "Q", "delta_recall@5": 0.0, "delta_ndcg@5": -0.2}
    ]
