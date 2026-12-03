"""G2: o documento hipotético orienta SOMENTE a busca vetorial, nunca vira uma fonte."""

import re

from rag_lab.modules.base import Services


class HyDE:
    def run(self, payload: dict, services: Services) -> dict:

        prompt = (
            "Escreva um parágrafo curto (de 2 a 3 frases, sem listas ou negrito) "
            "que responderia à pergunta em um documento. "
            "Será usado apenas como representação para busca, não como evidência."
        )

        texto_gerado = services.providers.chat(prompt, payload["question"])

        texto_limpo = re.sub(r"^\s*[-•]\s", "", texto_gerado, flags=re.MULTILINE)
        texto_limpo = " ".join(texto_limpo.replace("*", "").split())
        if not texto_limpo:
            raise RuntimeError("O HyDE recebeu um documento hipotético vazio do modelo.")

        payload["attributes"]["hyde"] = "DOCUMENTO HIPOTÉTICO: " + texto_limpo[:600]

        return payload
