"""Testes offline do experimento do G8 (experiments/g8/rodar.py): sem banco e sem modelo real."""

import importlib.util
import json
import sys
from contextlib import contextmanager
from copy import deepcopy

import numpy as np
import pytest
from conftest import ROOT, MemoryStore

from rag_lab.config import Settings, load_settings
from rag_lab.modules import reranking

SPEC = importlib.util.spec_from_file_location("g8_rodar", ROOT / "experiments/g8/rodar.py")
rodar = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = rodar  # necessário para @dataclass em módulo carregado por caminho
SPEC.loader.exec_module(rodar)

KS = (1, 3, 5, 10)


class LengthCrossEncoder:
    """Cross-encoder falso: nota maior para trechos mais longos, o oposto da ordem lexical."""

    def predict(self, pairs, batch_size=32, show_progress_bar=None):
        return np.asarray([len(text) for _, text in pairs], dtype=np.float32)


@pytest.fixture
def fake_cross_encoder(monkeypatch):
    monkeypatch.setattr(reranking, "load_cross_encoder", lambda *args: LengthCrossEncoder())


@pytest.fixture
def variants(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    return [(name, load_settings(path)) for name, path in rodar.DEFAULT_CONFIGS]


def chunk(source, text):
    return {"source": source, "text": text}


def question(trechos, documentos=None):
    return rodar.Question(
        id="Q",
        perfil="semantica",
        pergunta="?",
        responder=True,
        documentos=documentos or sorted({t["fonte"] for t in trechos}),
        trechos=trechos,
    )


def test_ranking_metrics_by_chunk_and_by_document():
    gold = question(
        [{"fonte": "a.md", "trecho": "fato um"}, {"fonte": "b.md", "trecho": "fato dois"}]
    )
    ranking = [chunk("c.md", "ruído"), chunk("a.md", "O FATO  úm."), chunk("c.md", "ruído")]

    metrics = rodar.ranking_metrics(ranking, gold, KS)

    assert metrics["first_rank"] == 2
    assert metrics["mrr"] == 0.5
    assert metrics["hit@1"] == 0.0
    assert metrics["recall@1"] == 0.0
    assert metrics["recall@3"] == 0.5
    assert metrics["doc_recall@3"] == 0.5
    assert metrics["cobertura"] == 0.5  # "fato dois" não veio: nenhum reranking o traria


def test_position_weighted_recall_calculated_by_hand():
    # 2 relevantes; um em 1º e outro em 4º. Ideal: 1º e 2º.
    ideal = 1 + 1 / np.log2(3)
    assert rodar.position_weighted_recall([1, 4], 2, 5) == pytest.approx(
        (1 + 1 / np.log2(5)) / ideal
    )
    # Fora do top k não conta; tudo no topo vale 1; sem relevantes vale 0.
    assert rodar.position_weighted_recall([6], 1, 5) == 0.0
    assert rodar.position_weighted_recall([2, 1], 2, 5) == pytest.approx(1.0)
    assert rodar.position_weighted_recall([], 0, 5) == 0.0


def test_position_weighted_recall_with_uniform_weight_is_the_original_recall():
    for ranks, total in (([1, 4], 2), ([3], 2), ([2, 5, 9], 3), ([], 1)):
        original = sum(1 for r in ranks if r <= 5) / total
        assert rodar.position_weighted_recall(
            ranks, total, 5, rodar.uniform_weight
        ) == pytest.approx(original)


def test_position_weighted_recall_sees_order_inside_the_top_k():
    # Mesmo recall@5 (1,0), mas o trecho em 1º vale mais do que em 5º.
    gold = question([{"fonte": "a.md", "trecho": "fato"}])
    first = rodar.ranking_metrics([chunk("a.md", "fato")] + [chunk("c.md", "x")] * 4, gold, KS)
    fifth = rodar.ranking_metrics([chunk("c.md", "x")] * 4 + [chunk("a.md", "fato")], gold, KS)

    assert first["recall@5"] == fifth["recall@5"] == 1.0
    assert first["recall_pos@5"] == 1.0
    assert fifth["recall_pos@5"] == pytest.approx(1 / np.log2(6))
    assert fifth["relevant_ranks"] == [5]


def test_metric_tables_list_only_questions_where_the_reading_changes():
    gold = question([{"fonte": "a.md", "trecho": "fato"}])
    ranked = {
        # S1: o relevante sobe do 4º para o 1º; o recall@5 não vê, a métrica modificada vê.
        ("B0", "S1"): [chunk("c.md", "x")] * 3 + [chunk("a.md", "fato")],
        ("R2", "S1"): [chunk("a.md", "fato")] + [chunk("c.md", "x")] * 3,
        # S2: nada muda.
        ("B0", "S2"): [chunk("a.md", "fato")],
        ("R2", "S2"): [chunk("a.md", "fato")],
    }
    records = [
        {
            "retriever": "bm25",
            "pool": 12,
            "variant": v,
            "id": q,
            "perfil": "semantica",
            "responder": True,
            **rodar.ranking_metrics(ranking, gold, KS),
        }
        for (v, q), ranking in ranked.items()
    ]
    summary = {
        f"bm25/12/{v}": {
            "geral": {
                m: np.mean([r[m] for r in records if r["variant"] == v])
                for m in ("recall@5", "recall_pos@5")
            }
        }
        for v in ("B0", "R2")
    }

    text = "\n".join(rodar.metric_tables(summary, records, ("bm25",), 12, ["B0", "R2"], 5))

    assert "| bm25 | S1 | semantica | 4 | 1 | +0.000 | +0.569 |" in text
    assert "| bm25 | S2 |" not in text
    unchanged = [r for r in records if r["id"] == "S2"]
    assert "Nenhuma" in "\n".join(
        rodar.metric_tables(summary, unchanged, ("bm25",), 12, ["B0", "R2"], 5)
    )


def test_match_checks_source_and_ignores_case_and_accents():
    snippet = {"fonte": "a.md", "trecho": "Reranking  reordena"}
    assert rodar.chunk_matches(chunk("a.md", "o RERANKING reordena a lista"), snippet)
    assert not rodar.chunk_matches(chunk("b.md", "o reranking reordena a lista"), snippet)


def test_g7_gold_is_loaded_with_documents_and_four_profiles():
    questions = rodar.load_gold(rodar.DEFAULT_GOLD)
    assert len(questions) == 24
    assert {q.perfil for q in questions} == {"literal", "semantica", "composta", "sem_resposta"}
    assert all(q.documentos and q.trechos for q in questions if q.responder)


def test_versioned_configs_differ_only_by_reranking(variants):
    rodar.check_variants(variants)
    names = {name: s for name, s in variants}
    assert not names["B0"].modules["reranking"].enabled
    assert names["R1"].reranking.strategy == "lexical"
    assert names["R2"].reranking.strategy == "cross_encoder"


def test_variant_that_changes_something_else_is_rejected(variants):
    data = variants[2][1].model_dump()
    data["pipeline"]["candidate_k"] = 20
    changed = [*variants[:2], ("R2", Settings.model_validate(data))]
    with pytest.raises(SystemExit, match="exceto pelo reranking"):
        rodar.check_variants(changed)


@pytest.mark.parametrize(("variant", "strategy"), [("R1", "lexical"), ("R2", "cross_encoder")])
def test_variant_rejects_the_other_reranking_strategy(variants, variant, strategy):
    configs = dict(variants)
    other = configs["R2" if variant == "R1" else "R1"]
    configs[variant] = other

    with pytest.raises(SystemExit, match=rf"{variant} .*{strategy}"):
        rodar.check_variants(list(configs.items()))


def test_baseline_with_reranking_is_rejected(variants):
    with pytest.raises(SystemExit, match="baseline"):
        rodar.check_variants([variants[1], variants[2]])


def test_configure_enables_one_retriever_and_keeps_every_candidate(variants):
    settings = rodar.configure(variants[0][1], "tfidf", 24)
    assert settings.modules["tfidf"].enabled
    assert not settings.modules["bm25"].enabled
    assert not settings.modules["embedding"].enabled
    assert settings.pipeline.top_k == settings.pipeline.candidate_k == 24


def test_evaluate_runs_the_real_pipeline_and_checks_the_trace(variants, fake_cross_encoder):
    store = MemoryStore()
    gold = [
        rodar.Question(
            id="Q1",
            perfil="literal",
            pergunta="BM25 utiliza busca lexical ou vetores?",
            responder=True,
            documentos=["b.txt"],
            trechos=[{"fonte": "b.txt", "trecho": "significados como vetores"}],
        ),
        rodar.Question(id="N1", perfil="sem_resposta", pergunta="BM25?", responder=False),
    ]
    label = {"retriever": "tfidf", "pool": 12}
    records = {}
    for name, settings in variants:
        configured = rodar.configure(settings, "tfidf", 12)
        records[name] = rodar.evaluate_variant(
            {**label, "variant": name}, configured, store, gold, KS, repeats=2
        )

    # A busca põe o trecho do BM25 em 1º; o certo, mais longo, sobe só com o cross-encoder.
    assert records["B0"][0]["reranking_ms"] < 1  # bypass: o módulo não roda
    assert records["R2"][0]["first_rank"] == 1
    assert records["B0"][0]["first_rank"] == records["R1"][0]["first_rank"] == 2
    assert "first_rank" not in records["R2"][1]  # sem resposta: fora das métricas
    summary = rodar.summarize([r for rows in records.values() for r in rows], KS)
    assert summary["tfidf/12/R2"]["geral"]["hit@1"] == 1.0


@pytest.mark.parametrize("variant", ["R1", "R2"])
def test_evaluate_keeps_questions_without_candidates(variants, variant, monkeypatch):
    settings = rodar.configure(dict(variants)[variant], "bm25", 12)
    questions = [
        rodar.Question(
            id="Q1",
            perfil="semantica",
            pergunta="hiperônimo xintoísta",
            responder=True,
            documentos=["a.txt"],
            trechos=[{"fonte": "a.txt", "trecho": "RAG recupera documentos relevantes"}],
        ),
        rodar.Question(id="N1", perfil="sem_resposta", pergunta="quasar", responder=False),
    ]

    def unexpected_load(*args):
        pytest.fail("O cross-encoder não deve carregar para uma lista vazia.")

    monkeypatch.setattr(reranking, "load_cross_encoder", unexpected_load)
    answerable, unanswerable = rodar.evaluate_variant(
        {"variant": variant}, settings, MemoryStore(), questions, KS, repeats=1
    )

    assert answerable["ranking"] == unanswerable["ranking"] == []
    assert answerable["top1_score"] is unanswerable["top1_score"] is None
    assert answerable["first_rank"] is None
    assert answerable["recall@5"] == answerable["mrr"] == 0.0
    assert "first_rank" not in unanswerable


def test_warm_up_uses_the_first_question_with_candidates(variants, monkeypatch):
    settings = rodar.configure(dict(variants)["R2"], "bm25", 12)
    questions = [
        rodar.Question(id="N1", perfil="sem_resposta", pergunta="quasar", responder=False),
        rodar.Question(id="N2", perfil="sem_resposta", pergunta="BM25?", responder=False),
    ]
    loaded = []

    def load_model(*args):
        loaded.append(args)
        return LengthCrossEncoder()

    monkeypatch.setattr(reranking, "load_cross_encoder", load_model)

    assert rodar.warm_up(settings, MemoryStore(), questions[:1]) is None
    assert loaded == []
    assert rodar.warm_up(settings, MemoryStore(), questions) is not None
    assert len(loaded) == 1


def test_wrong_trace_status_stops_the_experiment(variants, monkeypatch):
    monkeypatch.setattr(rodar, "reranking_step", lambda envelope: {"status": "executed"})
    gold = [rodar.Question(id="N1", perfil="sem_resposta", pergunta="BM25?", responder=False)]
    with pytest.raises(SystemExit, match="trace"):
        rodar.evaluate_variant(
            {"variant": "B0"},
            rodar.configure(variants[0][1], "bm25", 12),
            MemoryStore(),
            gold,
            KS,
            repeats=1,
        )


def test_worsened_lists_only_cases_where_the_position_got_worse():
    def record(variant, question_id, first_rank):
        return {
            "retriever": "bm25",
            "pool": 12,
            "variant": variant,
            "id": question_id,
            "perfil": "semantica",
            "responder": True,
            "first_rank": first_rank,
        }

    records = [
        record("B0", "S1", 2),
        record("R1", "S1", 5),
        record("R2", "S1", 1),
        record("B0", "S2", None),
        record("R2", "S2", 3),
        record("B0", "S3", 4),
        record("R2", "S3", None),
    ]
    cases = rodar.worsened(records)
    assert {(c["variant"], c["id"], c["depois"]) for c in cases} == {
        ("R1", "S1", 5),
        ("R2", "S3", None),
    }


class CorpusStore:
    """Guarda os trechos ingeridos em memória, no lugar do PostgreSQL."""

    def __init__(self, url):
        self.chunks = []

    def initialize(self):
        pass

    def replace_document(self, chunks, vectors, key):
        assert vectors is None  # sem embedding: a ingestão não chama o modelo
        self.chunks.extend(chunks)

    def all_chunks(self):
        return deepcopy(self.chunks)


@pytest.mark.parametrize("relative_paths", [False, True], ids=["defaults", "relative-paths"])
def test_main_runs_end_to_end_with_fakes(tmp_path, monkeypatch, fake_cross_encoder, relative_paths):
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    @contextmanager
    def fake_schema(url):
        yield url

    monkeypatch.setattr(rodar, "ensure_database", lambda url, name: f"dbname={name}")
    monkeypatch.setattr(rodar, "isolated_schema", fake_schema)
    monkeypatch.setattr(rodar, "model_revision", lambda model: None)
    monkeypatch.setattr("rag_lab.storage.PostgresStore", CorpusStore)

    args = ["--out", str(tmp_path), "--repeats", "1", "--pools", "6", "12"]
    if relative_paths:
        for name, path in rodar.DEFAULT_CONFIGS:
            args += [f"--{name.lower()}", str(path.relative_to(ROOT))]
        args += ["--gold", str(rodar.DEFAULT_GOLD.relative_to(ROOT))]

    assert rodar.main(args) == 0

    (run_dir,) = tmp_path.iterdir()
    result = json.loads((run_dir / "resultado.json").read_text(encoding="utf-8"))
    manifest = result["manifest"]
    assert manifest["documents"] == 12
    assert manifest["questions"] == 24
    assert manifest["pools"] == [6, 12]
    assert manifest["retrievers"] == ["bm25", "tfidf"]
    assert manifest["variants"]["R2"]["reranking"]["strategy"] == "cross_encoder"
    assert manifest["gold"] == "experiments/g7/perguntas_gabarito.yaml"
    for name, path in rodar.DEFAULT_CONFIGS:
        # Sempre com `/`, também no Windows: o manifesto não depende do sistema.
        assert manifest["variants"][name]["config"] == path.relative_to(ROOT).as_posix()
    assert len(result["summary"]) == 2 * 2 * 3  # recuperadores × listas × variantes
    tables = (run_dir / "tabelas.md").read_text(encoding="utf-8")
    for title in ("## T1", "## T4", "## T6", "## T7", "## T8", "## T9", "## T10"):
        assert title in tables
    record = next(r for r in result["records"] if r["responder"])
    assert {"recall@5", "recall_pos@5", "relevant_ranks"} <= record.keys()
