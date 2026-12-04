import importlib.util
import json
import sys

import pytest
import yaml
from conftest import ROOT


@pytest.fixture
def evaluator():
    path = ROOT / "experiments/g9/avaliar.py"
    spec = importlib.util.spec_from_file_location("g9_avaliar", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_evaluator_reads_only_the_selected_run(evaluator, tmp_path, monkeypatch):
    config = "g9-referencia"
    question = {
        "id": "L01",
        "perfil": "literal",
        "trechos_relevantes": [
            {"fonte": "acervo.md", "trecho": "A biblioteca abre cedo.", "essencial": True}
        ],
    }

    runs = [("anterior", 3, "Resposta anterior"), ("atual", 1, "Resposta atual")]
    for name, reps, answer in runs:
        directory = tmp_path / name
        (directory / config).mkdir(parents=True)
        corpus = directory / "corpus"
        corpus.mkdir()
        (corpus / "acervo.md").write_text("A biblioteca abre cedo.", encoding="utf-8")
        (directory / "perguntas_gabarito.yaml").write_text(
            yaml.safe_dump({"perguntas": [question]}), encoding="utf-8"
        )
        (directory / f"{config}.yaml").write_bytes((ROOT / f"config/{config}.yaml").read_bytes())
        envelope = {
            "retrieval": {"embedding": []},
            "evidence": [],
            "trace": [{"module": "sentence", "duration_ms": 1}],
            "context": "",
            "attributes": {},
            "answer": answer,
        }
        for run in range(1, reps + 1):
            (directory / config / f"L01-r{run}.json").write_text(
                json.dumps(envelope), encoding="utf-8"
            )
        (directory / ".complete").touch()

    current = tmp_path / "atual"
    monkeypatch.setattr(sys, "argv", ["avaliar.py", str(current)])
    evaluator.main()
    assert [row["resposta"] for row in evaluator.evaluate(current)] == ["Resposta atual"]
    assert (current / "metricas.csv").is_file()
    assert not (tmp_path / "anterior" / "metricas.csv").exists()

    (current / ".complete").unlink()
    with pytest.raises(SystemExit, match="2"):
        evaluator.main()


# Ranking da L01 (embedding): as frases necessárias são 01:4, 01:5 e 01:6.
L01_RANKING = ["01:6", "01:5", "01:4", "02:1", "01:8", "03:7", "02:2", "01:9"]
SOURCES = {
    "01": "01_emprestimos.md",
    "02": "02_cadastro.md",
    "03": "03_espacos.md",
}


def l01_candidates() -> list[dict]:
    """Candidatos com o texto real do documento 01 e texto genérico nos demais."""
    from rag_lab.ingestion import split_document

    path = ROOT / "experiments/g9/corpus" / SOURCES["01"]
    doc01 = {c.position: c.text for c in split_document(path.name, path.read_text(), 1000)}
    return [
        {
            "id": key,
            "source": SOURCES[key[:2]],
            "position": int(key[3:]),
            "text": doc01[int(key[3:])] if key[:2] == "01" else f"Trecho {key}.",
        }
        for key in L01_RANKING
    ]


def l01_envelope(evidence: list[dict], retrieval: dict | None = None) -> dict:
    return {
        "retrieval": retrieval or {"embedding": l01_candidates()},
        "evidence": evidence,
        "trace": [
            {"module": "embedding", "status": "executed"},
            {"module": "reranking", "status": "bypass"},
            {"module": "sentence", "status": "executed", "duration_ms": 1.0},
        ],
        "context": "\n\n".join(item["context_text"] for item in evidence),
        "attributes": {},
        "answer": "Resposta.",
    }


def reference_evidence() -> list[dict]:
    """Sem mesclagem: os 5 primeiros, cada um com a própria janela (aqui, só a âncora)."""
    return [{**c, "context_text": c["text"]} for c in l01_candidates()[:5]]


def merged_evidence() -> list[dict]:
    """Com mesclagem: 01:5, 01:4 e 01:8 foram absorvidas pela 01:6 e saíram da lista."""
    candidates = {c["id"]: c for c in l01_candidates()}
    host = candidates["01:6"]
    window = " ".join(candidates[k]["text"] for k in ("01:4", "01:5", "01:6", "01:8"))
    return [{**host, "context_text": window}, {**candidates["02:1"], "context_text": "x"}]


def write_run(directory, envelopes: dict[str, dict]):
    """Diretório de execução concluída, com o corpus, o gabarito da L01 e os YAMLs reais."""
    gabarito = yaml.safe_load((ROOT / "experiments/g9/perguntas_gabarito.yaml").read_text())
    l01 = next(q for q in gabarito["perguntas"] if q["id"] == "L01")
    (directory / "corpus").mkdir(parents=True)
    for path in (ROOT / "experiments/g9/corpus").glob("*.md"):
        (directory / "corpus" / path.name).write_bytes(path.read_bytes())
    (directory / "perguntas_gabarito.yaml").write_text(
        yaml.safe_dump({"perguntas": [l01]}, allow_unicode=True), encoding="utf-8"
    )
    for config, envelope in envelopes.items():
        (directory / f"{config}.yaml").write_bytes((ROOT / f"config/{config}.yaml").read_bytes())
        (directory / config).mkdir()
        (directory / config / "L01-r1.json").write_text(json.dumps(envelope), encoding="utf-8")
    (directory / ".complete").touch()
    return l01


def test_l01_original_recall_punishes_merge_and_search_recall_does_not(
    evaluator, tmp_path, monkeypatch
):
    write_run(
        tmp_path,
        {
            "g9-referencia": l01_envelope(reference_evidence()),
            "g9-mesclagem": l01_envelope(merged_evidence()),
        },
    )
    rows = {row["config"]: row for row in evaluator.evaluate(tmp_path)}
    reference, merged = rows["g9-referencia"], rows["g9-mesclagem"]

    # Métrica original da turma (evidências finais): 01:5 e 01:4 saíram da lista.
    assert reference["recall_original"] == 1.0
    assert merged["recall_original"] == 0.333
    # Busca, antes da janela: 3/3 nas duas.
    assert reference["recall_busca"] == merged["recall_busca"] == 1.0
    # Métrica modificada: as três frases continuam no contexto.
    assert reference["cobertura_ponderada"] == merged["cobertura_ponderada"] == 1.0
    # O aviso vale só para o recall_busca; o original difere de propósito.
    assert evaluator.recall_divergences(list(rows.values())) == []

    monkeypatch.setattr(sys, "argv", ["avaliar.py", str(tmp_path)])
    evaluator.main()
    tabelas = (tmp_path / "tabelas.md").read_text(encoding="utf-8")
    for header in ("recall@k original", "recall@k da busca", "Cobertura ponderada"):
        assert header in tabelas
    assert "| g9-mesclagem | 1 | 0.333 | 1.000 | 1.000 |" in tabelas


def test_recall_uses_only_top_k_of_the_search(evaluator):
    envelope = l01_envelope(reference_evidence())
    assert [c["id"] for c in evaluator.search_ranking(envelope, 2)] == ["01:6", "01:5"]


def test_recall_stops_with_more_than_one_retriever(evaluator):
    envelope = l01_envelope(
        reference_evidence(), {"bm25": l01_candidates(), "embedding": l01_candidates()}
    )
    with pytest.raises(SystemExit, match="exatamente um recuperador.*bm25, embedding"):
        evaluator.search_ranking(envelope, 5)
    with pytest.raises(SystemExit, match="nenhum"):
        evaluator.search_ranking({**envelope, "retrieval": {}}, 5)


def test_recall_stops_when_reranking_changed_the_order(evaluator):
    envelope = l01_envelope(reference_evidence())
    envelope["trace"][1]["status"] = "executed"
    with pytest.raises(SystemExit, match="Reranking"):
        evaluator.search_ranking(envelope, 5)


def test_recall_divergence_warns_only_within_the_same_segmentation(
    evaluator, tmp_path, monkeypatch, capsys
):
    other_search = {"embedding": list(reversed(l01_candidates()))}
    write_run(
        tmp_path,
        {
            "g9-referencia": l01_envelope(reference_evidence()),
            "g9-mesclagem": l01_envelope(merged_evidence(), other_search),
            "g9-segmentacao": l01_envelope(merged_evidence(), other_search),
        },
    )
    rows = evaluator.evaluate(tmp_path)
    [warning] = evaluator.recall_divergences(rows)
    assert "L01 rodada 1 (sentence-v1)" in warning
    assert "g9-referencia" in warning and "g9-mesclagem" in warning
    assert "g9-segmentacao" not in warning

    monkeypatch.setattr(sys, "argv", ["avaliar.py", str(tmp_path)])
    evaluator.main()
    assert "ATENÇÃO: recall_busca diferente para L01" in capsys.readouterr().err


def test_evaluator_handles_sentence_window_in_bypass(evaluator, tmp_path, monkeypatch):
    """Ablação: sem o módulo, não há attributes.sentence_window nem janela."""
    bypass = l01_envelope(reference_evidence())
    bypass["trace"][2] = {"module": "sentence", "status": "bypass", "duration_ms": 0.004}
    reference = l01_envelope(reference_evidence())
    write_run(tmp_path, {"g9-desligado": bypass, "g9-referencia": reference})

    rows = {row["config"]: row for row in evaluator.evaluate(tmp_path)}
    off = rows["g9-desligado"]
    assert off["sentence_ms"] == 0.004
    assert off["mescladas"] == 0
    assert off["recall_original"] == rows["g9-referencia"]["recall_original"]
    assert off["recall_busca"] == rows["g9-referencia"]["recall_busca"]
    assert off["cobertura_ponderada"] == rows["g9-referencia"]["cobertura_ponderada"]

    monkeypatch.setattr(sys, "argv", ["avaliar.py", str(tmp_path)])
    evaluator.main()
    tabelas = (tmp_path / "tabelas.md").read_text(encoding="utf-8").splitlines()
    principal = [line for line in tabelas if line.startswith("| g9-")]
    assert principal[0].startswith("| g9-desligado ")


@pytest.mark.parametrize(
    ("answer", "evidence_count", "expected"),
    [
        ("Prazo de 14 dias [1]. Renovação [2] [2]. Ver [7].", 2, (3, 1)),
        ("Sem fonte [0] e com fonte [1].", 2, (2, 1)),
        ("Lista de fontes [1, 2].", 2, (2, 0)),
        ("Não encontrei evidências na base para responder à pergunta.", 0, (0, 0)),
        (None, 0, (0, 0)),
    ],
)
def test_citations_count_distinct_and_nonexistent_sources(
    evaluator, answer, evidence_count, expected
):
    assert evaluator.citations(answer, evidence_count) == expected


def test_llm_time_and_citations_reach_csv_and_tables(evaluator, tmp_path, monkeypatch):
    answered = l01_envelope(reference_evidence())
    answered["trace"].append({"module": "generation", "status": "executed", "duration_ms": 900.0})
    answered["answer"] = "Duas renovações [1] [2], de sete dias cada [2]. Ver também [9]."
    # Sem evidência o pipeline não chama o LLM: não há a linha "generation" no trace.
    not_answered = l01_envelope([])
    not_answered["answer"] = "Não encontrei evidências na base para responder à pergunta."
    write_run(tmp_path, {"g9-referencia": answered, "g9-mesclagem": not_answered})

    rows = {row["config"]: row for row in evaluator.evaluate(tmp_path)}
    answered_row = rows["g9-referencia"]
    assert answered_row["llm_ms"] == 900.0
    assert answered_row["citacoes"] == 3
    assert answered_row["citacoes_invalidas"] == 1
    assert rows["g9-mesclagem"]["llm_ms"] is None
    assert rows["g9-mesclagem"]["citacoes"] == 0

    monkeypatch.setattr(sys, "argv", ["avaliar.py", str(tmp_path)])
    evaluator.main()
    csv_header = (tmp_path / "metricas.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "llm_ms,citacoes,citacoes_invalidas" in csv_header
    tabelas = (tmp_path / "tabelas.md").read_text(encoding="utf-8").splitlines()
    by_config = {line.split(" | ")[0]: line for line in tabelas if line.startswith("| g9-")}
    assert by_config["| g9-referencia"].endswith("| 900 | 3.0 | 1.0 |")
    assert by_config["| g9-mesclagem"].endswith("| — | 0.0 | 0.0 |")
