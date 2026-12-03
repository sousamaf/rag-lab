"""G8: reranking lexical (referência) e cross-encoder, sem baixar modelos no CI."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import with_modules
from pydantic import ValidationError

from rag_lab import cli
from rag_lab.config import Settings
from rag_lab.contracts import Envelope, Evidence
from rag_lab.doctor import check_environment
from rag_lab.modules import reranking
from rag_lab.modules.reranking import Reranking
from rag_lab.pipeline import Pipeline


class FakeCrossEncoder:
    """Imita CrossEncoder.predict: um float32 por par (pergunta, trecho), num array numpy."""

    def __init__(self, scores_by_text):
        self.scores_by_text = scores_by_text
        self.pairs = []

    def predict(self, pairs, batch_size=32, show_progress_bar=None):
        self.pairs.extend(pairs)
        return np.asarray([self.scores_by_text[text] for _, text in pairs], dtype=np.float32)


def with_reranking(settings, **options):
    data = settings.model_dump()
    data["reranking"].update(options)
    return Settings.model_validate(data)


def payload_with(services, question, texts):
    payload = Envelope(question=question).model_dump(mode="json")
    payload["evidence"] = [
        Evidence(id=f"t{i}", document_id="d", source="s.txt", position=i, text=text).model_dump(
            mode="json"
        )
        for i, text in enumerate(texts)
    ]
    return payload


@pytest.fixture
def fake_model(monkeypatch):
    def install(scores_by_text):
        model = FakeCrossEncoder(scores_by_text)
        monkeypatch.setattr(reranking, "load_cross_encoder", lambda *args: model)
        return model

    return install


def test_lexical_reference_is_kept_as_the_default(services):
    assert services.settings.reranking.strategy == "lexical"
    payload = payload_with(
        services,
        "Quem muda a ordem dos resultados?",
        ["Reranking reordena os candidatos.", "A ordem dos resultados muda."],
    )
    result = Reranking().run(payload, services)
    assert [e["id"] for e in result["evidence"]] == ["t1", "t0"]
    assert result["evidence"][0]["scores"]["reranking"] == pytest.approx(5 / 6)
    assert result["evidence"][1]["scores"]["reranking"] == 0
    assert result["attributes"]["reranking"]["model"] is None


def test_lexical_breaks_ties_by_id_like_the_original_code(services):
    payload = payload_with(services, "pergunta", ["sem relação", "nada em comum"])
    payload["evidence"].reverse()  # a busca entregou t1 antes de t0
    result = Reranking().run(payload, services)
    assert [e["id"] for e in result["evidence"]] == ["t0", "t1"]


def test_cross_encoder_promotes_paraphrase_without_shared_words(services, fake_model):
    services.settings = with_reranking(services.settings, strategy="cross_encoder")
    texts = ["A ordem dos resultados muda.", "Reranking reordena os candidatos."]
    model = fake_model({texts[0]: 0.2, texts[1]: 0.9})
    result = Reranking().run(payload_with(services, "Quem muda a ordem?", texts), services)

    assert [e["id"] for e in result["evidence"]] == ["t1", "t0"]
    assert result["evidence"][0]["scores"]["reranking"] == pytest.approx(0.9)
    # O par é lido junto: a pergunta acompanha cada trecho.
    assert model.pairs == [("Quem muda a ordem?", texts[0]), ("Quem muda a ordem?", texts[1])]
    record = result["attributes"]["reranking"]
    assert record["strategy"] == "cross_encoder"
    assert record["model"] == services.settings.reranking.model
    assert record["input_order"] == ["t0", "t1"]
    assert record["output_order"] == ["t1", "t0"]
    assert record["candidates"] == 2


def test_cross_encoder_ties_keep_retrieval_order(services, fake_model):
    services.settings = with_reranking(services.settings, strategy="cross_encoder")
    texts = ["primeiro", "segundo", "terceiro"]
    fake_model({"primeiro": 0.5, "segundo": 0.5, "terceiro": 0.7})
    payload = payload_with(services, "pergunta", texts)
    payload["evidence"].reverse()  # busca: t2, t1, t0
    result = Reranking().run(payload, services)
    assert [e["id"] for e in result["evidence"]] == ["t2", "t1", "t0"]


def test_cross_encoder_without_candidates_does_not_load_model(services, monkeypatch):
    services.settings = with_reranking(services.settings, strategy="cross_encoder")

    def fail(*args):
        raise AssertionError("o modelo não deveria ser carregado")

    monkeypatch.setattr(reranking, "load_cross_encoder", fail)
    result = Reranking().run(payload_with(services, "pergunta", []), services)
    assert result["evidence"] == []
    assert result["attributes"]["reranking"]["candidates"] == 0


def test_missing_library_fails_visibly_instead_of_falling_back(services, monkeypatch):
    services.settings = with_reranking(services.settings, strategy="cross_encoder")
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    reranking.load_cross_encoder.cache_clear()
    try:
        with pytest.raises(reranking.RerankingError, match="--extra rerank"):
            Reranking().run(payload_with(services, "pergunta", ["trecho"]), services)
    finally:
        reranking.load_cross_encoder.cache_clear()


def test_model_load_error_names_model_device_and_cause(services, monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("Invalid device string: 'gpu9'")

    services.settings = with_reranking(services.settings, strategy="cross_encoder", device="gpu9")
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=broken))
    reranking.load_cross_encoder.cache_clear()
    try:
        with pytest.raises(
            reranking.RerankingError, match=r"device=gpu9\)\. .* Causa: ValueError: Invalid device"
        ):
            Reranking().run(payload_with(services, "pergunta", ["trecho"]), services)
    finally:
        reranking.load_cross_encoder.cache_clear()


def test_model_is_built_once_with_configured_options(services, monkeypatch):
    built = []

    def cross_encoder(model, **options):
        built.append((model, options))
        return FakeCrossEncoder({"trecho": 1.0})

    services.settings = with_reranking(
        services.settings, strategy="cross_encoder", device="cpu", max_length=256, batch_size=4
    )
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=cross_encoder)
    )
    reranking.load_cross_encoder.cache_clear()
    try:
        first = Reranking().run(payload_with(services, "pergunta", ["trecho"]), services)
        Reranking().run(payload_with(services, "outra", ["trecho"]), services)
    finally:
        reranking.load_cross_encoder.cache_clear()

    # Como na API: a segunda pergunta reaproveita o modelo carregado.
    assert built == [(services.settings.reranking.model, {"device": "cpu", "max_length": 256})]
    assert type(first["evidence"][0]["scores"]["reranking"]) is float


def test_cli_shows_what_to_fix_instead_of_a_generic_failure(services, monkeypatch, capsys):
    settings = with_modules(services.settings, "bm25", "reranking")
    services.settings = with_reranking(settings, strategy="cross_encoder")
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    reranking.load_cross_encoder.cache_clear()
    monkeypatch.setattr(cli, "load_settings", lambda path: services.settings)
    monkeypatch.setattr(cli, "PostgresStore", lambda url: services.store)
    monkeypatch.setattr(cli, "Providers", lambda settings: services.providers)
    monkeypatch.setattr(sys, "argv", ["rag-lab", "query", "RAG significados"])
    try:
        with pytest.raises(SystemExit):
            cli.main()
    finally:
        reranking.load_cross_encoder.cache_clear()
    assert "--extra rerank" in capsys.readouterr().err


def test_pipeline_cites_the_reranked_source_first(services, fake_model):
    settings = with_modules(services.settings, "bm25", "reranking")
    services.settings = with_reranking(settings, strategy="cross_encoder")
    # BM25 coloca "a" primeiro (palavra RAG); o modelo prefere "c".
    fake_model({chunk.text: float(chunk.id == "c") for chunk in services.store.chunks})
    result = Pipeline(services).run(Envelope(question="RAG significados"))

    assert result.evidence[0].id == "c"
    assert result.evidence[0].citation == 1
    assert result.context.startswith("[1] b.txt")
    assert result.attributes["reranking"]["input_order"][0] == "a"
    assert [t["status"] for t in result.trace if t["module"] == "reranking"] == ["executed"]


def test_pipeline_discards_reranking_telemetry_on_bypass(services):
    services.settings = with_modules(services.settings, "bm25")
    envelope = Envelope(
        question="RAG significados",
        attributes={"reranking": {"strategy": "cross_encoder"}, "grupo": "G8"},
    )

    result = Pipeline(services).run(envelope)

    assert "reranking" not in result.attributes
    assert result.attributes["grupo"] == "G8"
    assert [t["status"] for t in result.trace if t["module"] == "reranking"] == ["bypass"]


def test_reranking_config_rejects_unknown_strategy_and_options(settings):
    with pytest.raises(ValidationError, match="reranking.strategy"):
        with_reranking(settings, strategy="llm")
    with pytest.raises(ValidationError, match="reranking.top_n"):
        with_reranking(settings, top_n=3)


def test_config_without_reranking_section_keeps_lexical(settings):
    data = settings.model_dump()
    del data["reranking"]
    assert Settings.model_validate(data).reranking.strategy == "lexical"


def test_doctor_reports_missing_cross_encoder_library(services, monkeypatch):
    settings = with_modules(services.settings, "embedding", "reranking")
    services.settings = with_reranking(settings, strategy="cross_encoder")
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    report = check_environment(services, offline=True)
    check = next(c for c in report["checks"] if c["check"] == "reranking_cross_encoder")
    assert check["ok"] is False
    assert "--extra rerank" in check["detail"]


def test_online_doctor_loads_the_configured_model(services, monkeypatch):
    services.settings = with_reranking(
        with_modules(services.settings, "bm25", "reranking"),
        strategy="cross_encoder",
        model="org/modelo-que-nao-existe",
    )

    def missing(*args):
        raise reranking.RerankingError("modelo não encontrado")

    monkeypatch.setattr("importlib.util.find_spec", lambda name: object())
    monkeypatch.setattr("rag_lab.doctor.load_cross_encoder", missing)
    offline = check_environment(services, offline=True)["checks"]
    assert next(c for c in offline if c["check"] == "reranking_cross_encoder")["ok"] is True
    services.providers.chat = lambda *args: "OK"
    online = check_environment(services)["checks"]
    check = next(c for c in online if c["check"] == "reranking_cross_encoder")
    assert check["ok"] is False
    assert "reranking.model" in check["detail"]
