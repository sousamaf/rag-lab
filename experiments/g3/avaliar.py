"""Avalia a recuperação com decomposição de perguntas usando o gabarito do G3."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import fmean, median
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent
CONFIG_ORDER = ("baseline", "referencia", "estruturada", "decomposicao")
REVIEW_FIELDS = ("fidelidade_0_a_2", "citacoes_corretas_s_n", "observacoes")
REPORT_COLUMNS = (
    "config",
    "perfil",
    "n",
    "falhas",
    "cobertura_partes_media",
    "cobertura_completa_taxa",
    "recall_trecho_medio",
    "wall_ms_mediana",
    "chat_calls_media",
    "embed_texts_media",
)


def calculate_digest(path: Path) -> str:
    # Normaliza CRLF para o hash não mudar entre Windows e Linux.
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def calculate_mean(values: list[float]) -> float | None:
    if not values:
        return None

    return round(fmean(values), 4)


def calculate_median(values: list[float]) -> float | None:
    if not values:
        return None

    return round(median(values), 3)


def extract_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    return [float(row[key]) for row in rows if row[key] is not None]


def format_label(item: dict[str, Any]) -> str:
    return f"{item['source']}:{item['position']}"


def evaluate_record(record: dict[str, Any], question: dict[str, Any], top_k: int) -> dict[str, Any]:
    """Uma parte exige todos os trechos nela listados; C13 requer dois na primeira parte."""
    row = {
        "config": record["config"],
        "question_id": record["question_id"],
        "perfil": question["perfil"],
        "rep": record["rep"],
        "status": record["status"],
        "wall_ms": record["wall_ms"],
        "chat_calls": record["calls"]["chat_calls"],
        "embed_calls": record["calls"]["embed_calls"],
        "embed_texts": record["calls"]["embed_texts"],
        "error": record.get("error", ""),
        "cobertura_partes": None,
        "cobertura_completa": None,
        "recall_trecho": None,
        "recall_documento": None,
        "primeiro_relevante": None,
        "mrr": None,
        "trechos_top_k": None,
        "score_primeiro": None,
        "consultas": None,
        "subperguntas_adicionadas": None,
        "llm_classificou_composta": None,
        "decomposicao_ms": None,
        "rotulos_top_k": None,
    }
    if record["status"] != "ok":
        if question["perfil"] != "sem_resposta":
            # Falha não entra como êxito de recuperação na comparação por intenção.
            row.update(
                cobertura_partes=0.0,
                cobertura_completa=0.0,
                recall_trecho=0.0,
                recall_documento=0.0,
                mrr=0.0,
            )
        return row

    envelope = record["envelope"]
    evidence = envelope["evidence"][:top_k]
    labels = [format_label(item) for item in evidence]
    attributes = envelope.get("attributes") or {}
    decomposition = attributes.get("decomposicao") or {}
    trace = next((item for item in envelope["trace"] if item["module"] == "decomposicao"), {})
    first_score = evidence[0]["score"] if evidence else None
    row.update(
        trechos_top_k=len(evidence),
        score_primeiro=first_score,
        consultas=len(envelope["queries"]),
        subperguntas_adicionadas=decomposition.get("adicionadas", 0),
        llm_classificou_composta=decomposition.get("composta"),
        decomposicao_ms=trace.get("duration_ms", 0),
        rotulos_top_k=" | ".join(labels),
    )
    relevant = set(question["relevantes"])
    if not relevant:
        return row

    found = set(labels)
    relevant_documents = {label.rsplit(":", 1)[0] for label in relevant}
    found_documents = {item["source"] for item in evidence}
    relevant_positions = []
    for position, label in enumerate(labels, start=1):
        if label in relevant:
            relevant_positions.append(position)

    covered_parts = 0
    for part in question["partes"]:
        if set(part) <= found:
            covered_parts += 1

    total_parts = len(question["partes"])
    first_relevant = relevant_positions[0] if relevant_positions else None
    row.update(
        cobertura_partes=round(covered_parts / total_parts, 4),
        cobertura_completa=float(covered_parts == total_parts),
        recall_trecho=round(len(found & relevant) / len(relevant), 4),
        recall_documento=round(
            len(found_documents & relevant_documents) / len(relevant_documents), 4
        ),
        primeiro_relevante=first_relevant,
        mrr=round(1 / first_relevant, 4) if first_relevant else 0.0,
    )
    return row


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["config"], row["perfil"])].append(row)

    summary = []
    for (config, profile), group_rows in sorted(groups.items()):
        successful_rows = [row for row in group_rows if row["status"] == "ok"]
        summary.append(
            {
                "config": config,
                "perfil": profile,
                "n": len(group_rows),
                "falhas": len(group_rows) - len(successful_rows),
                "cobertura_partes_media": calculate_mean(
                    extract_values(group_rows, "cobertura_partes")
                ),
                "cobertura_completa_taxa": calculate_mean(
                    extract_values(group_rows, "cobertura_completa")
                ),
                "recall_trecho_medio": calculate_mean(extract_values(group_rows, "recall_trecho")),
                "recall_documento_medio": calculate_mean(
                    extract_values(group_rows, "recall_documento")
                ),
                "mrr_medio": calculate_mean(extract_values(group_rows, "mrr")),
                "consultas_media": calculate_mean(extract_values(successful_rows, "consultas")),
                "subperguntas_media": calculate_mean(
                    extract_values(successful_rows, "subperguntas_adicionadas")
                ),
                "chat_calls_media": calculate_mean(extract_values(group_rows, "chat_calls")),
                "embed_texts_media": calculate_mean(extract_values(group_rows, "embed_texts")),
                "decomposicao_ms_mediana": calculate_median(
                    extract_values(successful_rows, "decomposicao_ms")
                ),
                "wall_ms_mediana": calculate_median(extract_values(group_rows, "wall_ms")),
            }
        )
    return summary


def build_comparison_sort_key(comparison: dict[str, Any]) -> tuple[int, str, int]:
    config_position = CONFIG_ORDER.index(comparison["config"])
    return (config_position, comparison["question_id"], comparison["rep"])


def compare_with_baseline(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows_by_case = {(row["config"], row["question_id"], row["rep"]): row for row in rows}
    comparisons = []
    for row in rows:
        if row["config"] == "baseline" or row["perfil"] != "composta":
            continue
        baseline_row = rows_by_case.get(("baseline", row["question_id"], row["rep"]))
        if baseline_row is None:
            continue

        coverage_before = float(baseline_row["cobertura_partes"] or 0)
        coverage_after = float(row["cobertura_partes"] or 0)
        comparisons.append(
            {
                "config": row["config"],
                "question_id": row["question_id"],
                "rep": row["rep"],
                "baseline_status": baseline_row["status"],
                "status": row["status"],
                "baseline_cobertura": coverage_before,
                "cobertura": coverage_after,
                "delta_cobertura": round(coverage_after - coverage_before, 4),
                "baseline_completa": baseline_row["cobertura_completa"],
                "completa": row["cobertura_completa"],
                "delta_wall_ms": round(row["wall_ms"] - baseline_row["wall_ms"], 3),
                "delta_chat_calls": row["chat_calls"] - baseline_row["chat_calls"],
                "delta_embed_texts": row["embed_texts"] - baseline_row["embed_texts"],
            }
        )

    return sorted(comparisons, key=build_comparison_sort_key)


def format_cell(value: Any) -> str:
    if value is None:
        return "—"

    return str(value)


def build_report(
    summary: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    records: list[dict[str, Any]],
    mode: str,
    retriever: str,
    reviewed_count: int = 0,
    review_total: int = 0,
) -> str:
    lines = [
        "# Avaliação G3 — Decomposição",
        "",
        f"Modo: `{mode}`. Recuperador: `{retriever}`. A qualidade principal considera os "
        "trechos do `evidence` no top-k.",
        "Uma parte só está coberta quando **todos** os trechos nela anotados aparecem; "
        "isso inclui os dois trechos da primeira parte de C13.",
        "Falhas contam como cobertura zero nas perguntas respondíveis e aparecem em coluna "
        "própria. Perguntas sem resposta não entram nas médias de cobertura ou recall.",
        "",
        "| Configuração | Perfil | n | Falhas | Cobertura partes | Cobertura completa | "
        "Recall trecho | Mediana ms | Chats médios | Textos embedded médios |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        cells = [format_cell(row[column]) for column in REPORT_COLUMNS]
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## Diferenças nas perguntas compostas", ""]
    for config in CONFIG_ORDER[1:]:
        improved = []
        worsened = []
        for comparison in comparisons:
            if comparison["config"] != config:
                continue
            if comparison["delta_cobertura"] > 0:
                improved.append(comparison["question_id"])
            if comparison["delta_cobertura"] < 0:
                worsened.append(comparison["question_id"])

        improved_text = ", ".join(improved) or "nenhuma"
        worsened_text = ", ".join(worsened) or "nenhuma"
        lines += [f"### {config}", "", f"Melhorou: {improved_text}. Piorou: {worsened_text}.", ""]

    failures = [record for record in records if record["status"] != "ok"]
    lines += ["## Falhas", "", f"Total: {len(failures)}.", ""]
    for record in failures:
        lines.append(f"- {record['config']} / {record['question_id']}: {record['status']}")

    lines += ["", "## Revisão humana", ""]
    if mode == "full":
        lines.append(
            f"Fidelidade revisada em {reviewed_count}/{review_total} respostas no arquivo "
            "`revisao_humana.csv`. Confira também as citações e observações por pergunta."
        )
    else:
        lines.append("Esta bateria mede só recuperação; a geração final foi omitida.")
    lines.append("")
    return "\n".join(lines)


def build_review_rows(
    records: list[dict[str, Any]], questions_by_id: dict[str, dict]
) -> list[dict[str, Any]]:
    review_rows = []
    for record in records:
        if record["status"] != "ok":
            continue

        envelope = record.get("envelope", {})
        sources = []
        for item in envelope.get("evidence", []):
            sources.append(f"[{item.get('citation')}] {format_label(item)} {item['text']}")

        expected_facts = questions_by_id[record["question_id"]]["deve_conter"]
        review_rows.append(
            {
                "config": record["config"],
                "question_id": record["question_id"],
                "rep": record["rep"],
                "pergunta": record["question"],
                "fatos_esperados": " | ".join(expected_facts),
                "resposta": envelope.get("answer", ""),
                "fontes": " | ".join(sources),
                "fidelidade_0_a_2": "",
                "citacoes_corretas_s_n": "",
                "observacoes": "",
            }
        )
    return review_rows


def keep_previous_review(review_path: Path, review_rows: list[dict[str, Any]]) -> None:
    """A nota humana só volta quando a resposta e as fontes da linha continuam iguais."""
    if not review_path.exists():
        return

    with review_path.open(encoding="utf-8-sig", newline="") as file:
        previous_rows = {}
        for row in csv.DictReader(file):
            rep = str(row.get("rep") or 1)
            previous_rows[(row["config"], row["question_id"], rep)] = row

    for row in review_rows:
        previous = previous_rows.get((row["config"], row["question_id"], str(row["rep"])))
        if previous is None:
            continue
        is_same_answer = previous["resposta"] == row["resposta"]
        is_same_sources = previous["fontes"] == row["fontes"]
        if is_same_answer and is_same_sources:
            for field in REVIEW_FIELDS:
                row[field] = previous.get(field, "")


def evaluate(run_dir: Path, gold_path: Path, out_dir: Path) -> dict[str, Any]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    signature = manifest["signature"]
    if signature["gabarito_sha256"] != calculate_digest(gold_path):
        raise ValueError("O gabarito mudou desde a coleta; não avalie contra outra versão")

    gold = yaml.safe_load(gold_path.read_text(encoding="utf-8"))
    questions_by_id = {question["id"]: question for question in gold["perguntas"]}
    record_paths = sorted(run_dir.glob("*/*.json"))
    records = [json.loads(path.read_text(encoding="utf-8")) for path in record_paths]
    if not records:
        raise ValueError("Nenhum registro de pergunta foi encontrado")

    rows = []
    for record in records:
        if record["mode"] != signature["mode"]:
            raise ValueError("Modos de coleta misturados")
        question = questions_by_id[record["question_id"]]
        top_k = manifest["configs"][record["config"]]["top_k"]
        rows.append(evaluate_record(record, question, top_k))

    summary = summarize(rows)
    comparisons = compare_with_baseline(rows)
    config_count = len(signature.get("config_sha256", manifest["configs"]))
    question_count = len(signature.get("question_ids", []))
    planned = config_count * question_count * signature.get("reps", 1)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "por_pergunta.csv", rows, list(rows[0]))
    write_csv(out_dir / "resumo.csv", summary, list(summary[0]))
    if comparisons:
        write_csv(out_dir / "comparacoes.csv", comparisons, list(comparisons[0]))

    reviewed_count = 0
    review_total = 0
    review_rows = []
    if signature["mode"] == "full":
        review_rows = build_review_rows(records, questions_by_id)
    if review_rows:
        review_path = out_dir / "revisao_humana.csv"
        keep_previous_review(review_path, review_rows)
        write_csv(review_path, review_rows, list(review_rows[0]))
        reviewed_count = sum(1 for row in review_rows if row["fidelidade_0_a_2"])
        review_total = len(review_rows)

    markdown = build_report(
        summary,
        comparisons,
        records,
        signature["mode"],
        # A primeira bateria, anterior ao BM25, não gravava o recuperador no manifesto.
        manifest.get("retriever", "embedding"),
        reviewed_count,
        review_total,
    )
    if planned and len(records) != planned:
        warning = f"> Bateria parcial: {len(records)} de {planned} registros planejados.\n\n"
        markdown = warning + markdown
    (out_dir / "relatorio.md").write_text(markdown, encoding="utf-8")

    return {
        "registros": len(records),
        "planejados": planned,
        "configuracoes": sorted({record["config"] for record in records}),
        "saida": str(out_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Avaliador da comparação controlada G3")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--gabarito", type=Path, default=ROOT / "perguntas_gabarito.yaml")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    out_dir = args.out_dir or ROOT / "results" / args.run_dir.name
    try:
        result = evaluate(args.run_dir, args.gabarito, out_dir)
    except Exception as error:
        print(f"Falha no avaliador G3: {error}", file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
