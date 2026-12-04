"""G9: expande cada sentença recuperada com suas vizinhas do MESMO documento."""

from itertools import combinations, zip_longest

from rag_lab.modules.base import Services

WINDOW_NEIGHBORS = "_sentence_window_neighbors"


def expand_within_budget(anchor: str, neighbors: dict, remaining: int) -> str:
    """Acrescenta vizinhas inteiras por proximidade, mantendo a ordem documental."""
    before, after = neighbors["before"], neighbors["after"]
    selected: tuple[list[str], list[str]] = ([], [])
    for distance, pair in enumerate(zip_longest(reversed(before), after)):
        options = [
            (len(text) + 1, side, text)
            for side, text in enumerate(pair)
            if text is not None and len(selected[side]) == distance
        ]
        if not options:
            break
        # À mesma distância, a menor deixa espaço para mais contexto.
        for cost, side, text in sorted(options):
            if cost <= remaining:
                selected[side].append(text)
                remaining -= cost
    return " ".join([*reversed(selected[0]), anchor, *selected[1]])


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


def window_plan(item: dict, radius: int) -> dict:
    """Recorte [p - r, p + r] de uma evidência, ainda sem absorver ninguém."""
    return {
        "item": item,
        "start": max(0, item["position"] - radius),
        "end": item["position"] + radius,
        "absorbed": [],
    }


def windows_overlap(a: dict, b: dict, respect_paragraphs: bool = False) -> bool:
    """Dois recortes do mesmo bloco que compartilham ao menos uma sentença."""
    return (
        same_block(a["item"], b["item"], respect_paragraphs)
        and a["start"] <= b["end"]
        and b["start"] <= a["end"]
    )


def plan_windows(
    evidence: list[dict], radius: int, merge: bool, respect_paragraphs: bool = False
) -> list[dict]:
    """Decide o intervalo de sentenças de cada evidência; mescla janelas sobrepostas.

    Percorre na ordem do ranking: a evidência mais bem colocada vira host e absorve
    as seguintes do mesmo documento cujas janelas cruzam a dela. Como o host cresce
    ao absorver, ele pode passar a cruzar uma janela criada antes; por isso a mescla
    se repete até nenhuma janela do mesmo bloco se sobrepor (fecho transitivo).
    """
    plans = [window_plan(item, radius) for item in evidence]
    if not merge:
        return plans
    merged = True
    while merged:
        merged = False
        for i, host in enumerate(plans):
            for guest in plans[i + 1 :]:
                if windows_overlap(host, guest, respect_paragraphs):
                    host["start"] = min(host["start"], guest["start"])
                    host["end"] = max(host["end"], guest["end"])
                    host["absorbed"] += [guest["item"]["id"], *guest["absorbed"]]
                    plans.remove(guest)
                    merged = True
                    break
            if merged:
                break
    return plans


def plan_merged_top_k(
    evidence: list[dict],
    radius: int,
    top_k: int,
    refill: bool,
    respect_paragraphs: bool = False,
) -> tuple[list[dict], list[str]]:
    """Mescla só os top_k primeiros, os mesmos que a referência enviaria ao LLM.

    Candidatos de fora do top_k nunca são absorvidos: absorvê-los faria o recorte
    crescer com texto que a referência não mandaria. Com `refill`, as vagas liberadas
    pela mescla são preenchidas na ordem do ranking, pulando quem se cruza com um
    recorte já presente. Devolve os recortes e os ids dos candidatos pulados.
    """
    plans = plan_windows(evidence[:top_k], radius, True, respect_paragraphs)
    skipped: list[str] = []
    if not refill:
        return plans, skipped
    for item in evidence[top_k:]:
        if len(plans) >= top_k:
            break
        candidate = window_plan(item, radius)
        if any(windows_overlap(candidate, plan, respect_paragraphs) for plan in plans):
            skipped.append(item["id"])
        else:
            plans.append(candidate)
    return plans, skipped


class SentenceWindow:
    def run(self, payload: dict, services: Services) -> dict:
        pipeline = services.settings.pipeline
        radius = pipeline.sentence_radius
        merge = services.settings.sentence.merge_overlaps
        refill = services.settings.sentence.refill
        respect = services.settings.sentence.respect_paragraphs
        if merge:
            plans, skipped = plan_merged_top_k(
                payload["evidence"], radius, pipeline.top_k, refill, respect
            )
        else:
            plans, skipped = plan_windows(payload["evidence"], radius, False, respect), []
        for plan in plans:
            item = plan["item"]
            chunks = services.store.window_chunks(
                item["document_id"],
                plan["start"],
                plan["end"],
                paragraph=paragraph_of(item, respect),
            )
            if (item["position"], item["text"]) not in chunks:
                raise RuntimeError(
                    f"Sentence Window sem texto para a sentença recuperada de "
                    f"{item['source']} (trecho {item['position']})."
                )
            item[WINDOW_NEIGHBORS] = {
                "before": [text for position, text in chunks if position < item["position"]],
                "after": [text for position, text in chunks if position > item["position"]],
            }
            item["context_text"] = " ".join(text for _, text in chunks)
        payload["evidence"] = [plan["item"] for plan in plans]
        metrics = window_metrics(payload["evidence"], radius, pipeline.top_k, respect)
        metrics["merge_overlaps"] = merge
        metrics["refill"] = refill
        metrics["respect_paragraphs"] = respect
        metrics["merged"] = {p["item"]["id"]: p["absorbed"] for p in plans if p["absorbed"]}
        metrics["skipped"] = skipped
        payload["attributes"]["sentence_window"] = metrics
        return payload
