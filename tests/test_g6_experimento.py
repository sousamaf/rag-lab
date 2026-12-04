"""Testes offline do experimento do G6 (experiments/g6/rodar.py): sem banco e sem Ollama."""

import importlib.util
import math
import os
import sys
from contextlib import contextmanager

import psycopg
import pytest
from conftest import ROOT, FakeProviders

from rag_lab.config import load_settings
from rag_lab.contracts import Chunk, Evidence
from rag_lab.modules.base import Services
from rag_lab.storage import PostgresStore

SPEC = importlib.util.spec_from_file_location("g6_rodar", ROOT / "experiments/g6/rodar.py")
rodar = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = rodar  # necessário para @dataclass em módulo carregado por caminho
SPEC.loader.exec_module(rodar)

KS = (1, 3, 5, 10)


def chunk(source, text, position=0):
    return {"source": source, "text": text, "position": position, "score": 0.5}


def test_match_ignores_case_accents_and_spaces_but_checks_source():
    snippet = {"fonte": "a.md", "trecho": "Busca  Híbrida combina rankings"}
    assert rodar.chunk_matches(chunk("a.md", "A busca hibrida COMBINA rankings."), snippet)
    assert not rodar.chunk_matches(chunk("b.md", "A busca hibrida combina rankings."), snippet)
    assert not rodar.chunk_matches(chunk("a.md", "Outro assunto."), snippet)
    assert not rodar.chunk_matches(chunk("a.md", "qualquer"), {"fonte": "a.md", "trecho": ""})


def test_ranking_metrics_manual_values():
    snippets = [{"fonte": "a.md", "trecho": "fato um"}, {"fonte": "a.md", "trecho": "fato dois"}]
    ranking = [
        chunk("a.md", "ruído"),
        chunk("a.md", "o fato um aparece"),
        chunk("a.md", "ruído"),
        chunk("a.md", "o fato dois aparece"),
        chunk("a.md", "o fato um de novo"),
    ]
    metrics = rodar.ranking_metrics(ranking, snippets, KS)
    assert metrics["recall@1"] == 0.0
    assert metrics["recall@3"] == 0.5
    assert metrics["recall@5"] == 1.0
    assert metrics["recall@10"] == 1.0
    assert metrics["hit@1"] == 0.0
    assert metrics["mrr"] == 0.5
    assert metrics["first_rank"] == 2
    # R_pos@k: relevantes nas posições 2 e 4; ideal = posições 1 e 2.
    ideal = 1 + 1 / math.log2(3)
    assert metrics["rpos@1"] == 0.0
    assert metrics["rpos@3"] == pytest.approx((1 / math.log2(3)) / ideal)
    assert metrics["rpos@5"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / ideal)


def test_position_weighted_recall_rewards_higher_positions():
    # Um trecho relevante: 1ª posição vale 1; 2ª posição vale 1/log2(3) (caso S03 do artigo).
    assert rodar.position_weighted_recall([1], 1, 5) == 1.0
    assert rodar.position_weighted_recall([2], 1, 5) == pytest.approx(0.631, abs=1e-3)
    # Recall@5 é igual (1,0) nos dois casos acima; o R_pos@5 distingue a ordem.
    assert rodar.position_weighted_recall([], 2, 5) == 0.0
    assert rodar.position_weighted_recall([6], 1, 5) == 0.0
    assert rodar.position_weighted_recall([1, 2], 2, 5) == pytest.approx(1.0)
    assert rodar.position_weighted_recall([1], 0, 5) == 0.0


def test_ranking_metrics_without_match():
    metrics = rodar.ranking_metrics([chunk("a.md", "nada")], [{"fonte": "a.md", "trecho": "x"}], KS)
    assert metrics["mrr"] == 0.0 and metrics["first_rank"] is None
    assert all(metrics[f"recall@{k}"] == 0.0 for k in KS)


def test_g7_gold_is_loaded_with_four_profiles():
    questions = rodar.load_gold(rodar.DEFAULT_GOLD)
    assert len(questions) == 24
    profiles = {q.perfil for q in questions}
    assert profiles == {"literal", "semantica", "composta", "sem_resposta"}
    assert all(q.trechos for q in questions if q.responder)
    assert all(not q.trechos for q in questions if not q.responder)


def test_hash_ignores_line_endings(tmp_path):
    lf, crlf = tmp_path / "lf.yaml", tmp_path / "crlf.yaml"
    lf.write_bytes(b"a: 1\nb: 2\n")
    crlf.write_bytes(b"a: 1\r\nb: 2\r\n")
    assert rodar.file_sha256_lf(lf) == rodar.file_sha256_lf(crlf)


def test_variant_configs_differ_only_by_query_prefix(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    b0 = load_settings(rodar.DEFAULT_B0)
    m1 = load_settings(rodar.DEFAULT_M1)
    assert b0.model_dump(exclude={"embedding"}) == m1.model_dump(exclude={"embedding"})
    assert b0.embedding.query_prefix == ""
    assert m1.embedding.query_prefix == "task: search result | query: "
    assert b0.embeddings.model == "embeddinggemma:300m"
    assert b0.tagging_method == "terms"
    assert max(KS) <= b0.pipeline.candidate_k


def test_extra_variants_change_only_the_embedding_section(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    b0 = load_settings(rodar.DEFAULT_B0)
    extras = {name: load_settings(path) for name, path in rodar.DEFAULT_EXTRAS}
    for extra in extras.values():
        assert b0.model_dump(exclude={"embedding"}) == extra.model_dump(exclude={"embedding"})
    assert extras["M1qa"].embedding.query_prefix == "task: question answering | query: "
    assert not extras["M1qa"].embedding.dual_query
    assert extras["M3"].embedding.query_prefix == "task: search result | query: "
    assert extras["M3"].embedding.dual_query


class GoldStore:
    """Store falso: devolve o trecho relevante em 1º lugar para a pergunta Q1."""

    def __init__(self):
        self.calls = []

    def search_vector(self, vector, key, limit):
        self.calls.append(key)
        texts = ["ruído", "O fato esperado está aqui."]
        return [
            Evidence(
                id=str(i), document_id="d", source="a.md", position=i, text=t, score=1 - i / 10
            )
            for i, t in enumerate(texts)
        ][:limit]


def test_evaluate_and_summarize_offline(settings):
    questions = [
        rodar.Question(
            "Q1",
            "semantica",
            "Onde está o fato?",
            True,
            [{"fonte": "a.md", "trecho": "fato esperado"}],
        ),
        rodar.Question("N1", "sem_resposta", "Pergunta fora da base?", False, []),
    ]
    records = []
    for name in ("B0", "M1"):
        services = Services(settings, GoldStore(), FakeProviders())
        records += rodar.evaluate_variant(name, services, questions, KS, repeats=2)
    q1 = next(r for r in records if r["id"] == "Q1")
    assert q1["first_rank"] == 2 and q1["recall@1"] == 0.0 and q1["recall@3"] == 1.0
    n1 = next(r for r in records if r["id"] == "N1")
    assert "mrr" not in n1 and n1["top1_score"] == pytest.approx(1.0)

    summary = rodar.summarize(records, KS)
    assert summary["B0"]["geral"]["mrr"] == pytest.approx(0.5)
    assert summary["M1"]["por_perfil"]["semantica"]["recall@3"] == 1.0
    tables = rodar.markdown_tables(summary, KS, records)
    assert "| 3 | 1.000 | 1.000 | +0.000 |" in tables
    assert "| Q1 | semantica | 2 | 2 |" in tables


def test_keyed_providers_uses_custom_key_and_delegates():
    keyed = rodar.KeyedProviders(FakeProviders(), "chave-m2")
    assert keyed.embedding_key == "chave-m2"
    assert keyed.embed(["a", "b"]) == [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]


class FakePostgresStore:
    """Imita o PostgresStore: guarda os trechos e devolve todos na busca."""

    instances = []

    def __init__(self, url):
        self.url = url
        self.rows = {}
        self.keys = set()
        FakePostgresStore.instances.append(self)

    def initialize(self):
        pass

    def replace_document(self, chunks, vectors, key):
        assert vectors is not None and len(vectors) == len(chunks)
        for c in chunks:
            self.rows[c.id] = c
        self.keys.add(key)

    def search_vector(self, vector, key, limit):
        assert key in self.keys
        return [
            Evidence(**c.model_dump(), score=1 / (i + 1))
            for i, c in enumerate(list(self.rows.values())[:limit])
        ]


class FakeRealProviders(FakeProviders):
    def __init__(self, settings):
        super().__init__()
        self.embedding_key = "fake-key"


def test_main_runs_end_to_end_with_fakes(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    created = []

    def fake_database(url, name):
        created.append((url, name))
        return f"dbname={name}"

    @contextmanager
    def fake_schema(url):
        yield url

    monkeypatch.setattr(rodar, "ensure_database", fake_database)
    monkeypatch.setattr(rodar, "isolated_schema", fake_schema)
    monkeypatch.setattr(rodar, "model_digest", lambda settings: None)
    monkeypatch.setattr("rag_lab.storage.PostgresStore", FakePostgresStore)
    monkeypatch.setattr("rag_lab.providers.Providers", FakeRealProviders)
    FakePostgresStore.instances.clear()

    assert rodar.main(["--out", str(tmp_path), "--repeats", "1"]) == 0

    assert created == [("postgresql://rag:rag@localhost:5432/rag", "rag_g6")]
    store = FakePostgresStore.instances[0]
    assert store.url == "dbname=rag_g6"
    assert store.keys == {"fake-key", "fake-key|g6-document-prefix"}
    (run_dir,) = tmp_path.iterdir()
    import json

    result = json.loads((run_dir / "resultado.json").read_text(encoding="utf-8"))
    assert result["manifest"]["documents"] == 12
    assert result["manifest"]["questions"] == 24
    assert list(result["summary"]) == ["B0", "M1", "M1qa", "M3", "M2"]
    assert result["manifest"]["variants"]["M3"]["dual_query"] is True
    assert "## T1" in (run_dir / "tabelas.md").read_text(encoding="utf-8")


@pytest.fixture
def database_url():
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Defina TEST_DATABASE_URL para testar PostgreSQL/pgvector reais")
    return url


@pytest.mark.integration
def test_experiment_rejects_the_database_used_by_the_lab(database_url):
    with psycopg.connect(database_url) as connection:
        name = connection.execute("SELECT current_database()").fetchone()[0]
    with pytest.raises(SystemExit, match="deve ser diferente"):
        rodar.ensure_database(database_url, name)


@pytest.mark.integration
def test_experiment_isolates_rounds_and_drops_their_schemas_on_exit(database_url):
    old = Chunk(id="old", document_id="old", source="old.md", position=0, text="Rodada anterior")
    new = Chunk(id="new", document_id="new", source="new.md", position=0, text="Rodada seguinte")
    vector = [1.0, 0.0, 0.0]

    with (
        pytest.raises(RuntimeError, match="interrompida"),
        rodar.isolated_schema(database_url) as old_url,
    ):
        old_store = PostgresStore(old_url)
        old_store.initialize()
        old_store.replace_document([old], [vector], "chave-M2")
        with old_store.connect() as connection:
            old_schema = connection.execute("SELECT current_schema() AS name").fetchone()["name"]

        with rodar.isolated_schema(database_url) as new_url:
            new_store = PostgresStore(new_url)
            new_store.initialize()
            new_store.replace_document([new], [vector], "chave-B0")
            assert [item.id for item in new_store.search_vector(vector, "chave-B0", 5)] == ["new"]
            assert [item.id for item in old_store.search_vector(vector, "chave-M2", 5)] == ["old"]
            with new_store.connect() as connection:
                result = connection.execute("SELECT current_schema() AS name")
                new_schema = result.fetchone()["name"]

        raise RuntimeError("rodada interrompida")

    with psycopg.connect(database_url) as connection:
        for schema in (old_schema, new_schema):
            assert connection.execute("SELECT to_regnamespace(%s)", (schema,)).fetchone()[0] is None
