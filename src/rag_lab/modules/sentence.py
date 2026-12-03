"""G9: expande cada sentença recuperada com suas vizinhas do MESMO documento."""

from itertools import combinations

from rag_lab.modules.base import Services


def paragraph_of(item: dict, respect_paragraphs: bool) -> int | None:
    """Parágrafo gravado pelo sentence-v2; None quando a janela pode atravessar parágrafos."""
    if not respect_paragraphs:
        return None
    paragraph = item.get("metadata", {}).get("paragraph")
    if paragraph is None:
        raise RuntimeError(
            f"Sentence Window: {item['source']} sem metadado 'paragraph'. "
            "Reingira os documentos com sentence.splitter: sentence-v2."
        )
    return paragraph


def same_block(a: dict, b: dict, respect_paragraphs: bool = False) -> bool:
    """Mesmo documento e, se pedido, mesmo parágrafo: só assim as janelas se tocam."""
    return a["document_id"] == b["document_id"] and paragraph_of(
        a, respect_paragraphs
    ) == paragraph_of(b, respect_paragraphs)


def count_overlapping_windows(
    evidence: list[dict], radius: int, respect_paragraphs: bool = False
) -> int:
    """Pares do mesmo documento cujas janelas [p - r, p + r] compartilham sentenças."""
    return sum(
        same_block(a, b, respect_paragraphs) and abs(a["position"] - b["position"]) <= 2 * radius
        for a, b in combinations(evidence, 2)
    )


def window_metrics(
    evidence: list[dict], radius: int, top_k: int, respect_paragraphs: bool = False
) -> dict:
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
        "overlapping_pairs": count_overlapping_windows(sent, radius, respect_paragraphs),
    }


def plan_windows(
    evidence: list[dict], radius: int, merge: bool, respect_paragraphs: bool = False
) -> list[dict]:
    """Decide o intervalo de sentenças de cada evidência; mescla janelas sobrepostas.

    Percorre na ordem do ranking: a evidência mais bem colocada vira host e absorve
    as seguintes do mesmo documento cujas janelas cruzam a dela. Como o host cresce
    ao absorver, ele pode passar a cruzar uma janela criada antes; por isso a mescla
    se repete até nenhuma janela do mesmo bloco se sobrepor (fecho transitivo).
    """
    plans = [
        {
            "item": item,
            "start": max(0, item["position"] - radius),
            "end": item["position"] + radius,
            "absorbed": [],
        }
        for item in evidence
    ]
    if not merge:
        return plans
    merged = True
    while merged:
        merged = False
        for i, host in enumerate(plans):
            for guest in plans[i + 1 :]:
                same = same_block(host["item"], guest["item"], respect_paragraphs)
                if same and guest["start"] <= host["end"] and guest["end"] >= host["start"]:
                    host["start"] = min(host["start"], guest["start"])
                    host["end"] = max(host["end"], guest["end"])
                    host["absorbed"] += [guest["item"]["id"], *guest["absorbed"]]
                    plans.remove(guest)
                    merged = True
                    break
            if merged:
                break
    return plans


class SentenceWindow:
    def run(self, payload: dict, services: Services) -> dict:
        pipeline = services.settings.pipeline
        radius = pipeline.sentence_radius
        merge = services.settings.sentence.merge_overlaps
        respect = services.settings.sentence.respect_paragraphs
        plans = plan_windows(payload["evidence"], radius, merge, respect)
        for plan in plans:
            item = plan["item"]
            # Só passa `paragraph` quando pedido: mantém a chamada antiga sem o recurso.
            scope = {"paragraph": paragraph_of(item, True)} if respect else {}
            if plan["absorbed"]:
                texts = [
                    services.store.window(item["document_id"], position, 0, **scope)
                    for position in range(plan["start"], plan["end"] + 1)
                ]
                text = " ".join(t for t in texts if t)
            else:
                text = services.store.window(
                    item["document_id"], item["position"], radius, **scope
                )
            if not text:
                raise RuntimeError(
                    f"Sentence Window sem texto para {item['source']} (trecho {item['position']})."
                )
            item["context_text"] = text
        payload["evidence"] = [plan["item"] for plan in plans]
        metrics = window_metrics(payload["evidence"], radius, pipeline.top_k, respect)
        metrics["merge_overlaps"] = merge
        metrics["respect_paragraphs"] = respect
        metrics["merged"] = {p["item"]["id"]: p["absorbed"] for p in plans if p["absorbed"]}
        payload["attributes"]["sentence_window"] = metrics
        return payload
