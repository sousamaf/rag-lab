"""G6: busca semântica por cosseno no pgvector, com prefixo de consulta opcional.

Modelos como o EmbeddingGemma foram treinados com instruções diferentes para consultas
e documentos (busca assimétrica). O prefixo configurado em `embedding.query_prefix` é
aplicado somente às perguntas, dentro deste módulo: os vetores dos trechos não mudam,
então a `embedding_key` é a mesma e a base não precisa ser reingerida.

Com `embedding.dual_query: true`, cada pergunta é vetorizada com e sem prefixo e a busca
usa a média normalizada dos dois vetores. Como os trechos são comparados por cosseno, isso
equivale a ordenar pela média dos dois cossenos, mantendo o score na escala original
(compatível com o Hybrid do G7). Custa uma vetorização a mais por pergunta, sem busca extra.

Com o prefixo vazio (padrão), o comportamento é idêntico ao original (baseline).
"""

import math

from rag_lab.modules.base import Services, add_ranking


def prefixed_queries(queries: list[str], prefix: str) -> list[str]:
    """Aplica o prefixo de consulta sem alterar a lista original do envelope."""
    return [f"{prefix}{query}" for query in queries] if prefix else list(queries)


def mean_unit_vector(first: list[float], second: list[float]) -> list[float]:
    """Média de dois vetores normalizados, renormalizada (centroide na esfera unitária)."""

    def unit(vector: list[float]) -> list[float]:
        norm = math.sqrt(sum(x * x for x in vector))
        return [x / norm for x in vector] if norm else list(vector)

    a, b = unit(first), unit(second)
    return unit([x + y for x, y in zip(a, b, strict=True)])


class Embedding:
    def run(self, payload: dict, services: Services) -> dict:
        config = services.settings.embedding
        prefix = config.query_prefix
        dual = config.dual_query and bool(prefix)
        queries = list(payload["queries"])
        texts = prefixed_queries(queries, prefix)
        if dual:
            # Versões sem prefixo no mesmo lote: uma única chamada ao modelo.
            texts += queries
        hypothetical = payload["attributes"].get("hyde")
        if hypothetical:
            # O documento hipotético do HyDE (G2) tem forma de documento, não de pergunta:
            # recebe o mesmo tratamento dos trechos indexados, sem prefixo de consulta.
            texts.append(hypothetical)
        vectors = services.providers.embed(texts)
        if dual:
            n = len(queries)
            fused = [mean_unit_vector(vectors[i], vectors[n + i]) for i in range(n)]
            vectors = fused + vectors[2 * n :]
        limit = services.settings.pipeline.candidate_k
        rankings = [
            services.store.search_vector(v, services.providers.embedding_key, limit)
            for v in vectors
        ]
        # Telemetria para inspeção e experimentos; não altera pergunta nem consultas.
        payload["attributes"]["embedding"] = {
            "query_prefix": prefix,
            "dual_query": dual,
            "queries": len(queries),
            "hyde_included": bool(hypothetical),
            "embedded_texts": len(texts),
        }
        return add_ranking(payload, "embedding", rankings, limit)
