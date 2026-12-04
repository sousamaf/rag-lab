"""G9 · Sentence Window: métrica original e métrica modificada sobre os envelopes salvos.

Uso, na raiz do repositório, depois de experiments/g9/rodar.sh:
    uv run python experiments/g9/avaliar.py data/results/g9/run-XXXXXXXX

Métrica original (definição da turma): recall_original, recall@k por trecho.
    Fração dos trechos relevantes do gabarito que estão no campo "text" das evidências
    FINAIS, as enviadas ao LLM. Todos os trechos pesam igual. Ponto cego: a mesclagem
    tira da lista os trechos absorvidos, mesmo com a frase deles no contexto, então a
    métrica "pune" a mesclagem.

Apoio: recall_busca, recall@k nos top_k primeiros candidatos da BUSCA
    (envelope["retrieval"] do único recuperador ativo), antes da janela. Mede o que a
    busca encontrou; por isso deve ser igual em todas as configurações com a mesma
    segmentação, e o script avisa se não for.

Métrica modificada: cobertura ponderada do contexto.
    Mede o que o LLM recebeu de fato (campo "context_text", com as vizinhas) e dá
    peso 2 aos trechos essenciais e peso 1 aos complementares:
        soma dos pesos dos trechos presentes no contexto / soma de todos os pesos.

Também registra o tamanho do contexto, as sentenças repetidas, o tempo do módulo, o tempo
da geração (entrada "generation" do trace; ausente quando não há evidência e o LLM não é
chamado), as citações [n] distintas da resposta e quantas apontam para uma fonte
inexistente (n = 0 ou n maior que o número de evidências). Não julga se a citação está
correta. Perguntas sem resposta na base ficam fora das médias das métricas de recall e
cobertura: não há trecho a recuperar.

Tabelas: (1) comparação principal, módulo desligado (ablação) x referência x mesclagem x
mesclagem com reposição; (2) variação do raio, 0 a 3, com mesclagem; (3) segmentação
sentence-v1 x sentence-v2 x limite de parágrafo.
Configurações sem resultados são omitidas.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import yaml

from rag_lab.ingestion import split_document

TABELAS = {
    "Comparação principal (baseline x implementação)": [
        "g9-desligado",
        "g9-referencia",
        "g9-mesclagem",
        "g9-mesclagem-reposicao",
    ],
    "Variação do raio (com mesclagem)": ["g9-raio0", "g9-mesclagem", "g9-raio2", "g9-raio3"],
    "Segmentação (raio 1, com mesclagem)": ["g9-mesclagem", "g9-segmentacao", "g9-paragrafo"],
}
CONFIGS = list(dict.fromkeys(c for configs in TABELAS.values() for c in configs))
PESO = {True: 2, False: 1}


def config_of(results: Path, config: str) -> dict:
    """O YAML copiado junto dos resultados (o que foi de fato usado na execução)."""
    return yaml.safe_load((results / f"{config}.yaml").read_text(encoding="utf-8"))


def corpus_sentences(corpus: Path, splitter: str, max_chars: int) -> list[str]:
    """Todas as sentenças do corpus, cortadas como na ingestão daquela configuração."""
    return [
        chunk.text
        for path in sorted(corpus.glob("*.md"))
        for chunk in split_document(
            path.name, path.read_text(encoding="utf-8"), max_chars, splitter
        )
    ]


def in_evidence(trecho: dict, evidence: list[dict], field: str) -> bool:
    """O trecho do gabarito aparece no campo indicado de alguma evidência da mesma fonte?"""
    return any(
        item["source"] == trecho["fonte"] and trecho["trecho"] in (item.get(field) or "")
        for item in evidence
    )


def search_ranking(envelope: dict, top_k: int) -> list[dict]:
    """Os top_k primeiros candidatos da busca, antes da janela e da mesclagem.

    Exige exatamente um recuperador: com vários, não há uma ordem única e escolher um
    em silêncio esconderia o problema. O Reranking reordena depois da busca, então a
    ordem do retrieval deixaria de ser a ordem enviada ao LLM.
    """
    executed = {t["module"] for t in envelope["trace"] if t.get("status") == "executed"}
    if "reranking" in executed:
        raise SystemExit(
            "recall@k do G9: o Reranking estava ligado; a ordem de retrieval não é a "
            "ordem final. Desligue o Reranking nos YAMLs do G9."
        )
    retrievers = sorted(envelope.get("retrieval", {}))
    if len(retrievers) != 1:
        found = ", ".join(retrievers) or "nenhum"
        raise SystemExit(
            "recall@k do G9 precisa de exatamente um recuperador ativo no envelope; "
            f"encontrado: {found}."
        )
    return envelope["retrieval"][retrievers[0]][:top_k]


def recall_at_k(trechos: list[dict], ranking: list[dict]) -> float:
    return sum(in_evidence(t, ranking, "text") for t in trechos) / len(trechos)


def recall_divergences(rows: list[dict]) -> list[str]:
    """Mesma pergunta, rodada e segmentação: o recall_busca deve ser igual entre configurações.

    A busca acontece antes da janela, então só a segmentação (que muda as sentenças da
    base) ou o top_k podem alterá-la legitimamente. O recall_original fica de fora: ele
    olha as evidências finais, que a mesclagem muda de propósito.
    """
    groups: dict[tuple, dict[str, float]] = defaultdict(dict)
    for row in rows:
        if row["recall_busca"] is not None:
            key = (row["segmentador"], row["top_k"], row["id"], row["rodada"])
            groups[key][row["config"]] = row["recall_busca"]
    return [
        f"recall_busca diferente para {question} rodada {rodada} ({segmentador}): "
        + ", ".join(f"{config}={value}" for config, value in values.items())
        for (segmentador, _, question, rodada), values in groups.items()
        if len(set(values.values())) > 1
    ]


def weighted_context_coverage(trechos: list[dict], evidence: list[dict]) -> float:
    total = sum(PESO[t["essencial"]] for t in trechos)
    found = sum(PESO[t["essencial"]] for t in trechos if in_evidence(t, evidence, "context_text"))
    return found / total


def repeated_sentences(context: str, sentences: list[str]) -> int:
    """Quantas vezes, além da primeira, alguma sentença do corpus aparece no contexto."""
    counts = Counter({s: context.count(s) for s in sentences})
    return sum(max(0, n - 1) for n in counts.values())


def module_ms(envelope: dict) -> float:
    return next(t["duration_ms"] for t in envelope["trace"] if t["module"] == "sentence")


def llm_ms(envelope: dict) -> float | None:
    """Tempo da geração; None quando não havia evidência e o LLM não foi chamado."""
    return next(
        (t["duration_ms"] for t in envelope["trace"] if t["module"] == "generation"), None
    )


# [1], [2] e também listas como [1, 2]: o prompt pede citações pelos números.
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def citations(answer: str | None, evidence_count: int) -> tuple[int, int]:
    """Citações distintas na resposta e quantas apontam para uma fonte inexistente."""
    cited = {
        int(number)
        for group in CITATION.findall(answer or "")
        for number in group.split(",")
    }
    invalid = sum(1 for n in cited if not 1 <= n <= evidence_count)
    return len(cited), invalid


def average(values: list, digits: int) -> str:
    """Média formatada, ignorando valores ausentes; "—" quando não há nenhum."""
    present = [v for v in values if v is not None]
    return f"{mean(present):.{digits}f}" if present else "—"


def evaluate(results: Path) -> list[dict]:
    gabarito_path = results / "perguntas_gabarito.yaml"
    gabarito = yaml.safe_load(gabarito_path.read_text(encoding="utf-8"))["perguntas"]
    rows = []
    for config in CONFIGS:
        if not (results / f"{config}.yaml").exists():
            continue
        settings = config_of(results, config)
        splitter = settings.get("sentence", {}).get("splitter", "sentence-v1")
        sentences = corpus_sentences(
            results / "corpus", splitter, settings["pipeline"]["max_sentence_chars"]
        )
        for question in gabarito:
            for path in sorted((results / config).glob(f"{question['id']}-r*.json")):
                envelope = json.loads(path.read_text(encoding="utf-8"))
                evidence = envelope["evidence"]  # apenas as evidências enviadas ao LLM
                top_k = settings["pipeline"]["top_k"]
                cited, invalid = citations(envelope["answer"], len(evidence))
                trechos = question["trechos_relevantes"]
                rows.append(
                    {
                        "config": config,
                        "raio": settings["pipeline"]["sentence_radius"],
                        "segmentador": splitter,
                        "top_k": top_k,
                        "id": question["id"],
                        "perfil": question["perfil"],
                        "rodada": path.stem.rsplit("-r", 1)[1],
                        "posicoes": " ".join(
                            f"{e['source'][:2]}:{e['position']}" for e in evidence
                        ),
                        "recall_original": round(recall_at_k(trechos, evidence), 3)
                        if trechos
                        else None,
                        "recall_busca": round(
                            recall_at_k(trechos, search_ranking(envelope, top_k)), 3
                        )
                        if trechos
                        else None,
                        "cobertura_ponderada": round(
                            weighted_context_coverage(trechos, evidence), 3
                        )
                        if trechos
                        else None,
                        "contexto_chars": len(envelope["context"]),
                        "sentencas_repetidas": repeated_sentences(envelope["context"], sentences),
                        "sentence_ms": module_ms(envelope),
                        "llm_ms": llm_ms(envelope),
                        "citacoes": cited,
                        "citacoes_invalidas": invalid,
                        "mescladas": sum(
                            len(v)
                            for v in envelope["attributes"]
                            .get("sentence_window", {})
                            .get("merged", {})
                            .values()
                        ),
                        "resposta": envelope["answer"],
                    }
                )
    return rows


def summary(rows: list[dict], configs: list[str] = CONFIGS) -> str:
    lines = [
        "| Configuração | Raio | recall@k original (evidências finais) "
        "| recall@k da busca (apoio) | Cobertura ponderada (modificada) "
        "| Contexto (caracteres) | Sentenças repetidas | Tempo do módulo (ms) "
        "| Tempo do LLM (ms) | Citações distintas | Citações a fonte inexistente |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for config in configs:
        mine = [r for r in rows if r["config"] == config]
        answerable = [r for r in mine if r["recall_original"] is not None]
        if not mine:
            continue
        lines.append(
            f"| {config} "
            f"| {mine[0]['raio']} "
            f"| {mean(r['recall_original'] for r in answerable):.3f} "
            f"| {mean(r['recall_busca'] for r in answerable):.3f} "
            f"| {mean(r['cobertura_ponderada'] for r in answerable):.3f} "
            f"| {mean(r['contexto_chars'] for r in mine):.0f} "
            f"| {mean(r['sentencas_repetidas'] for r in mine):.1f} "
            f"| {mean(r['sentence_ms'] for r in mine):.1f} "
            f"| {average([r['llm_ms'] for r in mine], 0)} "
            f"| {mean(r['citacoes'] for r in mine):.1f} "
            f"| {mean(r['citacoes_invalidas'] for r in mine):.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia uma execução concluída do G9.")
    parser.add_argument(
        "results", type=Path, help="Diretório informado por experiments/g9/rodar.sh"
    )
    results = parser.parse_args().results
    if not (results / ".complete").is_file():
        parser.error(f"{results} não é um diretório de execução concluída do G9.")
    rows = evaluate(results)
    if not rows:
        parser.error(f"Nenhum resultado encontrado em {results}.")
    with (results / "metricas.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tabelas = "\n\n".join(
        f"### {titulo}\n\n{summary(rows, configs)}"
        for titulo, configs in TABELAS.items()
        if any(r["config"] in configs for r in rows)
    )
    (results / "tabelas.md").write_text(tabelas + "\n", encoding="utf-8")
    print(tabelas)
    print("\nPor pergunta (rodada 1):")
    for r in rows:
        if r["rodada"] == "1":
            print(
                f"{r['config']:14} {r['id']} recall_original={r['recall_original']} "
                f"recall_busca={r['recall_busca']} "
                f"cobertura={r['cobertura_ponderada']} repetidas={r['sentencas_repetidas']} "
                f"mescladas={r['mescladas']} [{r['posicoes']}]"
            )
    for warning in recall_divergences(rows):
        print(f"ATENÇÃO: {warning}", file=sys.stderr)
    print(f"\nTabelas em Markdown: {results / 'tabelas.md'}")
    print(f"Detalhes, com as respostas: {results / 'metricas.csv'}")


if __name__ == "__main__":
    main()
