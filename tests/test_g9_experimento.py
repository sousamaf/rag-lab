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
