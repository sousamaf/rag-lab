"""Testes das métricas e da instrumentação próprias da bateria G3."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

from rag_lab.config import load_settings

ROOT = Path(__file__).resolve().parents[1]
GOLD_PATH = ROOT / "experiments/g3/perguntas_gabarito.yaml"


def import_script(name: str):
    """Os scripts do experimento não são pacote; o CI roda o pytest sem a raiz no sys.path."""
    path = ROOT / "experiments" / "g3" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"g3_{name}", path)
    module = importlib.util.module_from_spec(spec)
    # O dataclass do coletor procura o próprio módulo em sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


avaliar = import_script("avaliar")
rodar = import_script("rodar")


def find_question(question_id: str) -> dict:
    gold = yaml.safe_load(GOLD_PATH.read_text(encoding="utf-8"))
    return next(question for question in gold["perguntas"] if question["id"] == question_id)


def build_record(labels: list[str], *, status: str = "ok") -> dict:
    evidence = [
        {
            "source": label.rsplit(":", 1)[0],
            "position": int(label.rsplit(":", 1)[1]),
            "score": 1.0 - index / 10,
        }
        for index, label in enumerate(labels)
    ]
    return {
        "config": "decomposicao",
        "question_id": "C13",
        "perfil": "composta",
        "rep": 1,
        "status": status,
        "wall_ms": 100.0,
        "calls": {"chat_calls": 1, "embed_calls": 1, "embed_texts": 3},
        "envelope": {
            "evidence": evidence,
            "queries": ["pergunta", "subpergunta"],
            "attributes": {"decomposicao": {"adicionadas": 1, "composta": True}},
            "trace": [{"module": "decomposicao", "duration_ms": 20.0}],
        },
    }


def test_c13_requires_both_snippets_for_its_first_part() -> None:
    question = find_question("C13")
    one_missing = avaliar.evaluate_record(
        build_record(["01_calendario_matricula.md:2", "11_avaliacao_certificados.md:1"]),
        question,
        5,
    )
    assert one_missing["cobertura_partes"] == 0.5
    assert one_missing["cobertura_completa"] == 0
    assert one_missing["recall_trecho"] == 0.6667

    complete = avaliar.evaluate_record(
        build_record(
            [
                "01_calendario_matricula.md:2",
                "01_calendario_matricula.md:3",
                "11_avaliacao_certificados.md:1",
            ]
        ),
        question,
        5,
    )
    assert complete["cobertura_partes"] == 1
    assert complete["cobertura_completa"] == 1


def test_decomposition_failure_counts_as_zero_coverage() -> None:
    question = find_question("C13")
    result = avaliar.evaluate_record(build_record([], status="decomposition_error"), question, 5)
    assert result["cobertura_partes"] == 0
    assert result["cobertura_completa"] == 0


def test_retrieval_mode_skips_only_final_generation() -> None:
    class FakeProviders:
        def chat(self, system: str, user: str) -> str:
            return "subpergunta"

        def chat_json(self, system: str, user: str, *, schema: dict) -> str:
            return '{"composta": true, "subperguntas": ["subpergunta"]}'

        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[1.0] for _ in texts]

    providers = rodar.InstrumentedProviders(FakeProviders(), mode="retrieval")
    assert providers.chat("Você é um assistente didático. Responda", "pergunta").startswith("[")
    assert providers.chat("Decomponha", "pergunta") == "subpergunta"
    providers.chat_json("JSON", "pergunta", schema={})
    providers.embed(["a", "b"])
    assert providers.get_counts() == {
        "chat_calls": 2,
        "embed_calls": 1,
        "embed_texts": 2,
        "generation_skipped": 1,
    }


def test_each_battery_uses_a_single_retriever() -> None:
    for retriever in rodar.RETRIEVERS:
        config_paths = rodar.build_default_configs(retriever)
        settings_by_arm = {path.stem: load_settings(path) for path in config_paths}
        assert list(settings_by_arm) == list(rodar.ARMS)
        assert rodar.check_arms(settings_by_arm) == retriever

    mixed_arms = {
        "baseline": load_settings(ROOT / "experiments/g3/configs/baseline.yaml"),
        "decomposicao": load_settings(ROOT / "experiments/g3/configs/bm25/decomposicao.yaml"),
    }
    with pytest.raises(ValueError):
        rodar.check_arms(mixed_arms)


def test_trace_checks_real_bypass_and_execution() -> None:
    baseline_settings = load_settings(ROOT / "experiments/g3/configs/baseline.yaml")
    active_settings = load_settings(ROOT / "experiments/g3/configs/decomposicao.yaml")
    rodar.check_trace(
        {
            "question": "Q",
            "queries": ["Q"],
            "attributes": {},
            "trace": [{"module": "decomposicao", "status": "bypass"}],
        },
        baseline_settings,
    )
    rodar.check_trace(
        {
            "question": "Q",
            "queries": ["Q", "sub Q"],
            "attributes": {"decomposicao": {"adicionadas": 1}},
            "trace": [{"module": "decomposicao", "status": "executed"}],
        },
        active_settings,
    )


def test_evaluator_writes_paired_comparison(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest = {
        "signature": {"gabarito_sha256": avaliar.calculate_digest(GOLD_PATH), "mode": "retrieval"},
        "configs": {"baseline": {"top_k": 5}, "decomposicao": {"top_k": 5}},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    baseline_record = build_record(["11_avaliacao_certificados.md:1"])
    baseline_record["config"] = "baseline"
    active_record = build_record(
        [
            "01_calendario_matricula.md:2",
            "01_calendario_matricula.md:3",
            "11_avaliacao_certificados.md:1",
        ]
    )
    for record in (baseline_record, active_record):
        record.update(mode="retrieval", question="Pergunta C13")
        folder = run_dir / record["config"]
        folder.mkdir()
        (folder / "C13__rep1.json").write_text(json.dumps(record), encoding="utf-8")

    output = tmp_path / "analysis"
    assert avaliar.evaluate(run_dir, GOLD_PATH, output)["registros"] == 2
    with (output / "comparacoes.csv").open(encoding="utf-8-sig", newline="") as file:
        comparison = list(csv.DictReader(file))
    assert len(comparison) == 1
    assert float(comparison[0]["delta_cobertura"]) == 0.5
    assert (output / "relatorio.md").exists()


def test_full_evaluation_preserves_manual_review_on_rerun(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    folder = run_dir / "baseline"
    folder.mkdir(parents=True)
    manifest = {
        "signature": {"gabarito_sha256": avaliar.calculate_digest(GOLD_PATH), "mode": "full"},
        "configs": {"baseline": {"top_k": 5}},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    record = build_record(["01_calendario_matricula.md:0"])
    record.update(config="baseline", question_id="L01", mode="full", question="Pergunta L01")
    record["envelope"]["answer"] = "12 de março [1]"
    record["envelope"]["evidence"][0]["text"] = "Matrícula regular até 12 de março."
    (folder / "L01__rep1.json").write_text(json.dumps(record), encoding="utf-8")

    output = tmp_path / "analysis"
    avaliar.evaluate(run_dir, GOLD_PATH, output)
    review_path = output / "revisao_humana.csv"
    with review_path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    rows[0]["fidelidade_0_a_2"] = "2"
    rows[0]["citacoes_corretas_s_n"] = "s"
    rows[0]["observacoes"] = "Revisado manualmente."
    with review_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    avaliar.evaluate(run_dir, GOLD_PATH, output)
    with review_path.open(encoding="utf-8-sig", newline="") as file:
        preserved = list(csv.DictReader(file))
    assert preserved[0]["fidelidade_0_a_2"] == "2"
    assert preserved[0]["citacoes_corretas_s_n"] == "s"
    assert preserved[0]["observacoes"] == "Revisado manualmente."
    assert "1/1 respostas" in (output / "relatorio.md").read_text(encoding="utf-8")
