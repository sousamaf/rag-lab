"""G6: busca semântica por cosseno no pgvector, com prefixo de consulta opcional.

Modelos como o EmbeddingGemma foram treinados com instruções diferentes para consultas
e documentos (busca assimétrica). O prefixo configurado em `embedding.query_prefix` é
aplicado somente às perguntas, dentro deste módulo: os vetores dos trechos não mudam,
então a `embedding_key` é a mesma e a base não precisa ser reingerida.
Com o prefixo vazio (padrão), o comportamento é idêntico ao original (baseline).
"""

from rag_lab.modules.base import Services, add_ranking


def prefixed_queries(queries: list[str], prefix: str) -> list[str]:
    """Aplica o prefixo de consulta sem alterar a lista original do envelope."""
    return [f"{prefix}{query}" for query in queries] if prefix else list(queries)


class Embedding:
    def run(self, payload: dict, services: Services) -> dict:
        prefix = services.settings.embedding.query_prefix
        texts = prefixed_queries(list(payload["queries"]), prefix)
        hypothetical = payload["attributes"].get("hyde")
        if hypothetical:
            # O documento hipotético do HyDE (G2) tem forma de documento, não de pergunta:
            # recebe o mesmo tratamento dos trechos indexados, sem prefixo de consulta.
            texts.append(hypothetical)
        vectors = services.providers.embed(texts)
        limit = services.settings.pipeline.candidate_k
        rankings = [
            services.store.search_vector(v, services.providers.embedding_key, limit)
            for v in vectors
        ]
        # Telemetria para inspeção e experimentos; não altera pergunta nem consultas.
        payload["attributes"]["embedding"] = {
            "query_prefix": prefix,
            "queries": len(payload["queries"]),
            "hyde_included": bool(hypothetical),
            "embedded_texts": len(texts),
        }
        return add_ranking(payload, "embedding", rankings, limit)
