"""G2: o documento hipotético orienta SOMENTE a busca vetorial, nunca vira uma fonte."""

from rag_lab.modules.base import Services


class HyDE:
    def run(self, payload: dict, services: Services) -> dict:
        # Modificação G2: Prompt ajustado para gerar texto curto 
        prompt = (
            "Escreva um parágrafo curto (de 2 a 3 frases, sem listas ou negrito) "
            "que responderia à pergunta em um documento. "
            "Será usado apenas como representação para busca, não como evidência."
        )
        
        texto_gerado = services.providers.chat(prompt, payload["question"])
        
        # Limpeza simples e corte de segurança
        texto_limpo = texto_gerado.replace("*", "").replace("-", "").replace("\n", " ").strip()
        
        payload["attributes"]["hyde"] = texto_limpo[:600]
        
        return payload