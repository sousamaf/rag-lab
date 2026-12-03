"""Verifica as métricas do experimento do G5 (recall, MRR e médias por perfil)."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "experimentos/g5_bm25.py"
spec = importlib.util.spec_from_file_location("g5_bm25", SCRIPT)
g5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g5)


def top(*labels):
    return [{"id": label, "score": 10.0 - i} for i, label in enumerate(labels)]


def test_evaluate_hit_at_first_position():
    result = g5.evaluate(top("a.txt:0", "b.txt:1"), ["a.txt:0"])
    assert result == {"recall_trecho": 1.0, "recall_documento": 1.0, "mrr": 1.0, "primeiro": 1}


def test_evaluate_partial_recall_and_reciprocal_rank():
    result = g5.evaluate(top("x.txt:0", "a.txt:1", "z.txt:2"), ["a.txt:1", "a.txt:3"])
    assert result["recall_trecho"] == pytest.approx(0.5)
    assert result["mrr"] == pytest.approx(0.5)
    assert result["primeiro"] == 2


def test_evaluate_document_recall_counts_other_chunks_of_same_document():
    result = g5.evaluate(top("a.txt:0"), ["a.txt:3"])
    assert result["recall_trecho"] == 0.0
    assert result["recall_documento"] == 1.0
    assert result["mrr"] == 0.0
    assert result["primeiro"] is None


def test_evaluate_miss_everything():
    result = g5.evaluate(top("x.txt:0"), ["a.txt:1"])
    assert result == {"recall_trecho": 0.0, "recall_documento": 0.0, "mrr": 0.0, "primeiro": None}


def test_evaluate_unanswerable_reports_results_and_first_score():
    assert g5.evaluate(top("a.txt:0", "b.txt:0"), []) == {"resultados": 2, "score1": 10.0}
    assert g5.evaluate([], []) == {"resultados": 0, "score1": 0.0}


def test_summarize_averages_by_profile():
    questions = [
        {"id": "L1", "perfil": "literal", "relevantes": ["a:0"]},
        {"id": "L2", "perfil": "literal", "relevantes": ["a:1"]},
        {"id": "N1", "perfil": "sem_resposta", "relevantes": []},
        {"id": "N2", "perfil": "sem_resposta", "relevantes": []},
    ]
    per_question = {
        "L1": {"recall_trecho": 1.0, "recall_documento": 1.0, "mrr": 1.0, "primeiro": 1},
        "L2": {"recall_trecho": 0.0, "recall_documento": 1.0, "mrr": 0.0, "primeiro": None},
        "N1": {"resultados": 3, "score1": 4.0},
        "N2": {"resultados": 0, "score1": 0.0},
    }
    summary = g5.summarize(per_question, questions)
    assert summary["literal"] == {"recall_trecho": 0.5, "recall_documento": 1.0, "mrr": 0.5}
    assert summary["sem_resposta"] == {"com_resultado": 0.5, "score_1o": 2.0}
    assert summary["com_resposta"]["mrr"] == 0.5


def load_topk():
    import sys

    sys.path.insert(0, str(SCRIPT.parent))
    try:
        spec = importlib.util.spec_from_file_location("g5_topk", SCRIPT.parent / "g5_topk.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(SCRIPT.parent))


def test_topk_split_is_disjoint_and_stratified_by_profile():
    topk = load_topk()
    questions = [
        {"id": f"{p}{i}", "perfil": p, "relevantes": []}
        for p in ("literal", "composta")
        for i in range(5)
    ]
    train, test = topk.split_questions(questions)
    assert {q["id"] for q in train}.isdisjoint(q["id"] for q in test)
    assert len(train) + len(test) == len(questions)
    for profile in ("literal", "composta"):
        assert sum(q["perfil"] == profile for q in train) == 3
        assert sum(q["perfil"] == profile for q in test) == 2


def test_topk_tie_break_prefers_reference_parameters():
    topk = load_topk()
    reference = {"k1": 1.5, "b": 0.75, "idf": "lucene", "min_idf": 0}
    assert topk.distance_from_default(reference) == 0
    assert topk.distance_from_default({**reference, "b": 0.0}) > 0
    assert topk.distance_from_default({**reference, "idf": "okapi"}) == 1
    assert topk.distance_from_default({**reference, "min_idf": 1.5}) == 1


def test_topk_summarize_at_counts_unanswerable_with_evidence():
    topk = load_topk()
    questions = [
        {"id": "L1", "perfil": "literal", "relevantes": ["a.txt:0"]},
        {"id": "N1", "perfil": "sem_resposta", "relevantes": []},
        {"id": "N2", "perfil": "sem_resposta", "relevantes": []},
    ]
    rows = {"L1": top("a.txt:0"), "N1": top("x.txt:0"), "N2": []}
    summary = topk.summarize_at(rows, questions)
    assert summary["n_com_resposta"] == 1
    assert summary["mrr"] == 1.0
    assert summary["sem_resposta_com_evidencia"] == 0.5


def test_g5_configs_are_valid_and_only_bm25_retrieves(monkeypatch):
    from rag_lab.config import load_settings

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("RAG_TAG_CLASSIFIER", "llm")
    folder = SCRIPT.parent / "g5-configs"
    for name, idf in (("baseline", "lucene"), ("ativo", "classic")):
        settings = load_settings(folder / f"{name}.yaml")
        enabled = {m for m, switch in settings.modules.items() if switch.enabled}
        assert enabled == {"bm25"}
        assert settings.modules["bm25"].idf == idf


def load_weighted():
    import sys

    sys.path.insert(0, str(SCRIPT.parent))
    try:
        spec = importlib.util.spec_from_file_location(
            "g5_ponderado", SCRIPT.parent / "g5_ponderado.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(SCRIPT.parent))


def test_weighted_recall_values_essential_chunks_more():
    weighted = load_weighted()
    relevant, essential = ["a:0", "b:0", "c:0"], ["a:0"]
    assert weighted.weighted_recall(["a:0"], relevant, essential) == pytest.approx(0.5)
    assert weighted.weighted_recall(["b:0"], relevant, essential) == pytest.approx(0.25)
    assert weighted.weighted_recall(relevant, relevant, essential) == 1.0
    assert weighted.weighted_recall(["x:0"], relevant, essential) == 0.0


def test_weighted_recall_matches_original_when_weights_do_not_differ():
    weighted = load_weighted()
    relevant, found = ["a:0", "b:0"], ["b:0", "x:0"]
    original = g5.evaluate(top(*found), relevant)["recall_trecho"]
    assert weighted.weighted_recall(found, relevant, ["a:0"], weight=1.0) == original
    assert weighted.weighted_recall(found, relevant, relevant) == original


def test_weighted_scopes_exclude_unanswerable_questions():
    weighted = load_weighted()
    questions = [
        {"id": "L1", "perfil": "literal", "relevantes": ["a:0"]},
        {"id": "L2", "perfil": "literal", "relevantes": ["a:1"]},
        {"id": "N1", "perfil": "sem_resposta", "relevantes": []},
    ]
    result = weighted.scopes(questions)
    assert [q["id"] for q in result["todas"]] == ["L1", "L2"]
    assert [q["id"] for q in result["teste"]] == ["L2"]
