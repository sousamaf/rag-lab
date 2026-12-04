"""G10: compressão extrativa. A seleção mantém trechos literais e a fonte original."""

import re

from rag_lab.modules.base import Services, tokens
from rag_lab.modules.sentence import WINDOW_NEIGHBORS


class Compressao:
    def run(self, payload: dict, services: Services) -> dict:
        query = set(tokens(payload["question"]))
        for item in payload["evidence"]:
            neighbors = item.get(WINDOW_NEIGHBORS)
            if neighbors is not None:
                for side, sentences in neighbors.items():
                    neighbors[side] = [s for s in sentences if query & set(tokens(s))]
                item["context_text"] = " ".join(
                    [*neighbors["before"], item["text"], *neighbors["after"]]
                )
                continue
            text = item.get("context_text") or item["text"]
            sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
            relevant = [s for s in sentences if query & set(tokens(s))]
            item["context_text"] = " ".join(relevant) if relevant else item["text"]
        return payload
