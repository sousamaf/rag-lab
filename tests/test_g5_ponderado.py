"""Execução completa do g5_ponderado.py: corpus isolado, manifesto e gabaritos reduzidos."""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experimentos"


@pytest.fixture(scope="module")
def script():
    sys.path.insert(0, str(EXPERIMENTS))
    try:
        spec = importlib.util.spec_from_file_location(
            "g5_ponderado", EXPERIMENTS / "g5_ponderado.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(EXPERIMENTS))


@pytest.fixture(autouse=True)
def unreachable_database(monkeypatch):
    """O experimento precisa rodar sem banco: o endereço aponta para uma porta sem serviço."""
    monkeypatch.setenv("DATABASE_URL", "postgresql://rag:rag@127.0.0.1:1/inexistente")
    monkeypatch.setenv("RAG_TAG_CLASSIFIER", "terms")


def gold_questions():
    return json.loads((EXPERIMENTS / "g5_gold.json").read_text(encoding="utf-8"))["perguntas"]


def write_gold(path, questions):
    path.write_text(json.dumps({"perguntas": questions}, ensure_ascii=False), encoding="utf-8")
    return str(path)


def pick(*ids):
    return [q for q in gold_questions() if q["id"] in ids]


def manifest(folder):
    return json.loads((folder / "manifesto.json").read_text(encoding="utf-8"))


def table_rows(folder):
    lines = (folder / "tabela.md").read_text(encoding="utf-8").splitlines()
    return {
        cells[0]: cells[1:]
        for cells in ([c.strip() for c in line.strip("|").split("|")] for line in lines[2:])
        if len(cells) > 1
    }


def test_full_run_uses_only_the_versioned_corpus_and_records_it(script, tmp_path):
    script.main(["--out", str(tmp_path)])
    corpus = manifest(tmp_path)["corpus"]
    assert corpus["diretorio"] == "experimentos/g5-corpus"
    assert corpus["trechos"] == 61
    assert len(corpus["documentos"]) == 12
    assert len(corpus["sha256"]) == 64
    assert manifest(tmp_path)["recortes_omitidos"] == []
    rows = table_rows(tmp_path)
    assert rows["todas"] == ["24", "0.833", "0.826", "-0.007", "0.826", "0.819", "-0.007"]
    assert rows["teste"] == ["12", "0.875", "0.875", "+0.000", "0.875", "0.875", "+0.000"]
    envelope = json.loads((tmp_path / "ativo/C1.json").read_text(encoding="utf-8"))
    assert envelope["attributes"]["bm25"]["chunks"] == corpus["trechos"]


def test_corpus_hash_changes_when_the_consulted_chunks_change(script, tmp_path):
    original = EXPERIMENTS / "g5-corpus"
    copy = tmp_path / "corpus"
    shutil.copytree(original, copy)

    def summary(folder):
        return script.corpus_summary(folder, script.CorpusStore(folder, 1000))

    assert summary(copy)["sha256"] == summary(original)["sha256"]
    (copy / "extra.txt").write_text("O BM25 ordena trechos.", encoding="utf-8")
    changed = summary(copy)
    assert changed["trechos"] == 62
    assert changed["sha256"] != summary(original)["sha256"]


def test_corpus_store_keeps_the_database_order(script):
    chunks = script.CorpusStore(EXPERIMENTS / "g5-corpus", 1000).all_chunks()
    keys = [(c.document_id, c.position) for c in chunks]
    assert keys == sorted(keys)


def test_reduced_gold_with_two_literal_questions_omits_empty_scopes(script, tmp_path, capsys):
    gold = write_gold(tmp_path / "gold.json", pick("L1", "L2"))
    out = tmp_path / "out"
    script.main(["--gold", gold, "--out", str(out)])
    assert manifest(out)["recortes_omitidos"] == ["semantica", "composta"]
    assert set(table_rows(out)) == {"todas", "teste", "literal"}
    assert "Recortes omitidos por não terem perguntas: semantica, composta." in (
        capsys.readouterr().out
    )


def test_single_question_also_omits_the_test_half(script, tmp_path):
    gold = write_gold(tmp_path / "gold.json", pick("L1"))
    out = tmp_path / "out"
    script.main(["--gold", gold, "--out", str(out)])
    assert manifest(out)["recortes_omitidos"] == ["teste", "semantica", "composta"]
    assert set(table_rows(out)) == {"todas", "literal"}


@pytest.mark.parametrize(
    ("questions", "message"),
    [
        (lambda: pick("N1", "N2"), "nenhuma pergunta com trechos relevantes"),
        (lambda: [], "nenhuma pergunta com trechos relevantes"),
        (
            lambda: [{**pick("L1")[0], "relevantes": ["x.txt:0"], "essenciais": ["x.txt:0"]}],
            "trechos ausentes do corpus",
        ),
        (lambda: [{**pick("L1")[0], "essenciais": []}], "precisa de `essenciais`"),
        (lambda: [{**pick("L1")[0], "essenciais": ["bm25.txt:0"]}], "fora de `relevantes`"),
        (lambda: [{"id": "X1"}], "faltam os campos"),
    ],
)
def test_invalid_gold_stops_with_an_explanation(script, tmp_path, questions, message):
    gold = write_gold(tmp_path / "gold.json", questions())
    with pytest.raises(SystemExit, match=message):
        script.main(["--gold", gold, "--out", str(tmp_path / "out")])
