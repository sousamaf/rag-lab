"""G8: reranking, a segunda passagem sobre os candidatos já recuperados.

A estratégia vem de `reranking.strategy` no YAML:

- lexical: referência do professor. A nota é a fração das palavras da pergunta que
  aparecem no trecho. É barata, mas não reconhece sinônimos nem paráfrases.
- cross_encoder: um modelo lê a pergunta e o trecho juntos, como um único texto, e
  devolve uma nota de relevância para o par. Reconhece paráfrases, mas executa uma
  inferência por candidato.

O módulo só reordena. Quem corta em `top_k` é `build_context`, no orquestrador.
Se a estratégia escolhida não puder executar, o erro sobe: não há troca silenciosa
para a referência lexical.
"""

from __future__ import annotations

from functools import lru_cache
from time import perf_counter

from rag_lab.config import RerankingConfig
from rag_lab.modules.base import Services, tokens

INSTALL_HINT = "Instale o extra do G8 com: uv sync --frozen --extra rerank"


class RerankingError(RuntimeError):
    """O cross-encoder não pode ser usado; a mensagem diz o que corrigir."""


def lexical_scores(question: str, texts: list[str]) -> list[float]:
    query = set(tokens(question))
    return [len(query & set(tokens(text))) / max(len(query), 1) for text in texts]


@lru_cache(maxsize=2)
def load_cross_encoder(model: str, device: str | None, max_length: int):
    """Carrega uma vez por processo; a API reaproveita o modelo entre perguntas."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as error:
        raise RerankingError(
            f"A estratégia 'cross_encoder' exige sentence-transformers. {INSTALL_HINT}"
        ) from error
    try:
        return CrossEncoder(model, device=device, max_length=max_length)
    except Exception as error:
        raise RerankingError(
            f"Não foi possível carregar o cross-encoder '{model}' (device={device}). "
            "Confira reranking.model e reranking.device; no primeiro uso, o modelo é baixado "
            f"do Hugging Face. Causa: {type(error).__name__}: {error}"
        ) from error


def cross_encoder_scores(
    model, question: str, texts: list[str], config: RerankingConfig
) -> list[float]:
    pairs = [(question, text) for text in texts]
    scores = model.predict(pairs, batch_size=config.batch_size, show_progress_bar=False)
    return [float(score) for score in scores]


class Reranking:
    def run(self, payload: dict, services: Services) -> dict:
        config = services.settings.reranking
        evidence = payload["evidence"]
        question = payload["question"]
        texts = [item["text"] for item in evidence]
        input_order = [item["id"] for item in evidence]
        load_ms = 0.0

        start = perf_counter()
        if config.strategy == "lexical":
            scores = lexical_scores(question, texts)
        elif not evidence:
            scores = []  # sem candidatos, não há motivo para carregar o modelo
        else:
            model = load_cross_encoder(config.model, config.device, config.max_length)
            load_ms = (perf_counter() - start) * 1000
            start = perf_counter()
            scores = cross_encoder_scores(model, question, texts, config)
        scoring_ms = (perf_counter() - start) * 1000

        for item, score in zip(evidence, scores, strict=True):
            item["scores"]["reranking"] = score
        if config.strategy == "lexical":
            # Referência preservada como o professor escreveu: empate desfeito pelo id.
            evidence.sort(key=lambda e: (-e["scores"]["reranking"], e["id"]))
        else:
            # Ordenação estável: em empate, vale a ordem que a busca entregou.
            evidence.sort(key=lambda e: -e["scores"]["reranking"])

        # Registro para o experimento: posição antes e depois, sem rodar a busca duas vezes.
        payload["attributes"]["reranking"] = {
            "strategy": config.strategy,
            "model": config.model if config.strategy == "cross_encoder" else None,
            "candidates": len(evidence),
            "input_order": input_order,
            "output_order": [item["id"] for item in evidence],
            "load_ms": round(load_ms, 3),
            "scoring_ms": round(scoring_ms, 3),
        }
        return payload
