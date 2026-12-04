"""G1: reformulações preservam a pergunta original como uma das buscas."""

from rag_lab.modules.base import Services, add_queries


class MultiQuery:
    def run(self, payload: dict, services: Services) -> dict:
        limit = services.settings.pipeline.expanded_queries
        generated = services.providers.chat(
            f"Reformule a pergunta em até {limit} versões para busca documental. "
            "Preserve o sentido, o escopo e as entidades da pergunta original; não acrescente "
            "assuntos ou fatos novos. Retorne somente as reformulações, uma por linha, sem "
            "preâmbulo, numeração ou marcadores. Não responda à pergunta.",
            payload["question"],
        )
        add_queries(payload, generated, limit)
        return payload
