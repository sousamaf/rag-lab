"""G9: expande cada sentença recuperada com suas vizinhas do MESMO documento."""

from itertools import combinations

from rag_lab.modules.base import Services


def count_overlapping_windows(evidence: list[dict], radius: int) -> int:
    """Pares do mesmo documento cujas janelas [p - r, p + r] compartilham sentenças."""
    return sum(
        a["document_id"] == b["document_id"] and abs(a["position"] - b["position"]) <= 2 * radius
        for a, b in combinations(evidence, 2)
    )


def window_metrics(evidence: list[dict], radius: int, top_k: int) -> dict:
    """Mede só os top_k trechos, os candidatos a ir ao LLM.

    Os valores são anteriores ao corte por max_context_chars e à Compressão, que
    podem encurtar o contexto efetivamente enviado.
    """
    sent = evidence[:top_k]
    return {
        "radius": radius,
        "evidence_count": len(sent),
        "original_chars": sum(len(item["text"]) for item in sent),
        "window_chars": sum(len(item["context_text"]) for item in sent),
        "overlapping_pairs": count_overlapping_windows(sent, radius),
    }

def plan_windows(evidence: list[dict], radius: int, merge: bool) -> list[dict]:
    """Decide o intervalo de sentenças de cada evidência; mescla janelas sobrepostas.

    Percorre na ordem do ranking: a evidência mais bem colocada vira host e absorve
    as seguintes do mesmo documento cujas janelas cruzam a dela.
    """
    plans = []
    for item in evidence:
        start = max(0, item["position"] - radius)
        end = item["position"] + radius
        host = None
        for plan in plans:
            same_document = plan["item"]["document_id"] == item["document_id"]
            overlaps = start <= plan["end"] and end >= plan["start"]
            if merge and same_document and overlaps:
                host = plan
                break
        if host:
            host["start"] = min(host["start"], start)
            host["end"] = max(host["end"], end)
            host["absorbed"].append(item["id"])
        else:
            plans.append({"item": item, "start": start, "end": end, "absorbed": []})
    return plans

class SentenceWindow:
    def run(self, payload: dict, services: Services) -> dict:
        pipeline = services.settings.pipeline
        radius = pipeline.sentence_radius
        merge = services.settings.sentence.merge_overlaps
        plans = plan_windows(payload["evidence"], radius, merge)
        for plan in plans:
            item = plan["item"]
            if plan["absorbed"]:
                texts = [
                    services.store.window(item["document_id"], position, 0)
                    for position in range(plan["start"], plan["end"] + 1)
                ]
                text = " ".join(t for t in texts if t)
            else:
                text = services.store.window(item["document_id"], item["position"], radius)
            if not text:
                raise RuntimeError(
                    f"Sentence Window sem texto para {item['source']} (trecho {item['position']})."
                )
            item["context_text"] = text
        payload["evidence"] = [plan["item"] for plan in plans]
        metrics = window_metrics(payload["evidence"], radius, pipeline.top_k)
        metrics["merge_overlaps"] = merge
        metrics["merged"] = {p["item"]["id"]: p["absorbed"] for p in plans if p["absorbed"]}
        payload["attributes"]["sentence_window"] = metrics
        return payload
