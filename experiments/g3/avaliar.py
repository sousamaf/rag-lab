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


def digest(path: Path) -> str:
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def mean(values: list[float]) -> float | None:
    return round(fmean(values), 4) if values else None


def evaluate_record(record: dict[str, Any], spec: dict[str, Any], top_k: int) -> dict[str, Any]:
    """Uma parte exige todos os trechos nela listados; C13 requer dois na primeira parte."""
    row = {
        "config": record["config"],
        "question_id": record["question_id"],
        "perfil": spec["perfil"],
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
        if spec["perfil"] != "sem_resposta":
            # Falha não entra como êxito de recuperação na comparação por intenção.
            row.update(
                cobertura_partes=0.0,
                cobertura_completa=0.0,
                recall_trecho=0.0,
                recall_documento=0.0,
                mrr=0.0,
            )
        return row

    env = record["envelope"]
    evidence = env["evidence"][:top_k]
    labels = [f"{item['source']}:{item['position']}" for item in evidence]
    found = set(labels)
    parts = [set(part) for part in spec["partes"]]
    relevant = set(spec["relevantes"])
    relevant_docs = {label.rsplit(":", 1)[0] for label in relevant}
    found_docs = {item["source"] for item in evidence}
    attributes = env.get("attributes") or {}
    decomp = attributes.get("decomposicao") or {}
    trace = next((item for item in env["trace"] if item["module"] == "decomposicao"), {})
    row.update(
        trechos_top_k=len(evidence),
        score_primeiro=evidence[0]["score"] if evidence else None,
        consultas=len(env["queries"]),
        subperguntas_adicionadas=decomp.get("adicionadas", 0),
        llm_classificou_composta=decomp.get("composta"),
        decomposicao_ms=trace.get("duration_ms", 0),
        rotulos_top_k=" | ".join(labels),
    )
    if not relevant:
        return row

    positions = [i for i, label in enumerate(labels, start=1) if label in relevant]
    covered_parts = sum(part <= found for part in parts)
    row.update(
        cobertura_partes=round(covered_parts / len(parts), 4),
        cobertura_completa=float(covered_parts == len(parts)),
        recall_trecho=round(len(found & relevant) / len(relevant), 4),
        recall_documento=round(len(found_docs & relevant_docs) / len(relevant_docs), 4),
        primeiro_relevante=positions[0] if positions else None,
        mrr=round(1 / positions[0], 4) if positions else 0.0,
    )
    return row


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fields} for row in rows)


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["config"], row["perfil"])].append(row)
    summary = []
    for (config, perfil), items in sorted(groups.items()):
        successful = [item for item in items if item["status"] == "ok"]

        def values(key: str, source: list[dict[str, Any]]) -> list[float]:
            return [float(item[key]) for item in source if item[key] is not None]

        summary.append(
            {
                "config": config,
                "perfil": perfil,
                "n": len(items),
                "falhas": len(items) - len(successful),
                "cobertura_partes_media": mean(values("cobertura_partes", items)),
                "cobertura_completa_taxa": mean(values("cobertura_completa", items)),
                "recall_trecho_medio": mean(values("recall_trecho", items)),
                "recall_documento_medio": mean(values("recall_documento", items)),
                "mrr_medio": mean(values("mrr", items)),
                "consultas_media": mean(values("consultas", successful)),
                "subperguntas_media": mean(values("subperguntas_adicionadas", successful)),
                "chat_calls_media": mean(values("chat_calls", items)),
                "embed_texts_media": mean(values("embed_texts", items)),
                "decomposicao_ms_mediana": round(median(values("decomposicao_ms", successful)), 3)
                if successful
                else None,
                "wall_ms_mediana": round(median(values("wall_ms", items)), 3),
            }
        )
    return summary


def compare_with_baseline(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_case = {(r["config"], r["question_id"], r["rep"]): r for r in rows}
    comparisons = []
    for row in rows:
        if row["config"] == "baseline" or row["perfil"] != "composta":
            continue
        base = by_case.get(("baseline", row["question_id"], row["rep"]))
        if base is None:
            continue
        before = float(base["cobertura_partes"] or 0)
        after = float(row["cobertura_partes"] or 0)
        comparisons.append(
            {
                "config": row["config"],
                "question_id": row["question_id"],
                "rep": row["rep"],
                "baseline_status": base["status"],
                "status": row["status"],
                "baseline_cobertura": before,
                "cobertura": after,
                "delta_cobertura": round(after - before, 4),
                "baseline_completa": base["cobertura_completa"],
                "completa": row["cobertura_completa"],
                "delta_wall_ms": round(row["wall_ms"] - base["wall_ms"], 3),
                "delta_chat_calls": row["chat_calls"] - base["chat_calls"],
                "delta_embed_texts": row["embed_texts"] - base["embed_texts"],
            }
        )
    return sorted(
        comparisons, key=lambda r: (CONFIG_ORDER.index(r["config"]), r["question_id"], r["rep"])
    )


def report(
    summary: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    records: list[dict[str, Any]],
    mode: str,
    reviewed: int = 0,
    review_total: int = 0,
) -> str:
    lines = [
        "# Avaliação G3 — Decomposição",
        "",
        f"Modo: `{mode}`. A qualidade principal considera os trechos do `evidence` no top-k.",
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

        def fmt(value: Any) -> str:
            return "—" if value is None else str(value)

        lines.append(
            "| "
            + " | ".join(
                fmt(row[key])
                for key in (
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
            )
            + " |"
        )
    lines += ["", "## Diferenças nas perguntas compostas", ""]
    for name in CONFIG_ORDER[1:]:
        subset = [r for r in comparisons if r["config"] == name]
        better = [r["question_id"] for r in subset if r["delta_cobertura"] > 0]
        worse = [r["question_id"] for r in subset if r["delta_cobertura"] < 0]
        lines += [
            f"### {name}",
            "",
            f"Melhorou: {', '.join(better) or 'nenhuma'}. Piorou: {', '.join(worse) or 'nenhuma'}.",
            "",
        ]
    failures = [r for r in records if r["status"] != "ok"]
    lines += ["## Falhas", "", f"Total: {len(failures)}.", ""]
    for item in failures:
        lines.append(f"- {item['config']} / {item['question_id']}: {item['status']}")
    lines += ["", "## Revisão humana", ""]
    if mode == "full":
        lines.append(
            f"Fidelidade revisada em {reviewed}/{review_total} respostas no arquivo "
            "`revisao_humana.csv`. Confira também as citações e observações por pergunta."
        )
    else:
        lines.append("Esta bateria mede só recuperação; a geração final foi omitida.")
    lines.append("")
    return "\n".join(lines)


def evaluate(run_dir: Path, gabarito: Path, out_dir: Path) -> dict[str, Any]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["signature"]["gabarito_sha256"] != digest(gabarito):
        raise ValueError("O gabarito mudou desde a coleta; não avalie contra outra versão")
    specs = {q["id"]: q for q in yaml.safe_load(gabarito.read_text(encoding="utf-8"))["perguntas"]}
    records = [
        json.loads(path.read_text(encoding="utf-8")) for path in sorted(run_dir.glob("*/*.json"))
    ]
    if not records:
        raise ValueError("Nenhum registro de pergunta foi encontrado")
    rows = []
    for record in records:
        config = record["config"]
        if record["mode"] != manifest["signature"]["mode"]:
            raise ValueError("Modos de coleta misturados")
        rows.append(
            evaluate_record(
                record, specs[record["question_id"]], manifest["configs"][config]["top_k"]
            )
        )
    summary = summarize(rows)
    comparisons = compare_with_baseline(rows)
    signature = manifest["signature"]
    planned = (
        len(signature.get("config_sha256", manifest["configs"]))
        * len(signature.get("question_ids", []))
        * signature.get("reps", 1)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "por_pergunta.csv", rows, list(rows[0]))
    write_csv(out_dir / "resumo.csv", summary, list(summary[0]))
    if comparisons:
        write_csv(out_dir / "comparacoes.csv", comparisons, list(comparisons[0]))
    reviewed = 0
    review_total = 0
    if manifest["signature"]["mode"] == "full":
        human = [
            {
                "config": r["config"],
                "question_id": r["question_id"],
                "rep": r["rep"],
                "pergunta": r["question"],
                "fatos_esperados": " | ".join(specs[r["question_id"]]["deve_conter"]),
                "resposta": r.get("envelope", {}).get("answer", ""),
                "fontes": " | ".join(
                    f"[{item.get('citation')}] {item['source']}:{item['position']} {item['text']}"
                    for item in r.get("envelope", {}).get("evidence", [])
                ),
                "fidelidade_0_a_2": "",
                "citacoes_corretas_s_n": "",
                "observacoes": "",
            }
            for r in records
            if r["status"] == "ok"
        ]
        if human:
            review_path = out_dir / "revisao_humana.csv"
            if review_path.exists():
                with review_path.open(encoding="utf-8-sig", newline="") as file:
                    prior = {
                        (row["config"], row["question_id"], str(row.get("rep") or 1)): row
                        for row in csv.DictReader(file)
                    }
                for row in human:
                    old = prior.get((row["config"], row["question_id"], str(row["rep"])))
                    if (
                        old
                        and old["resposta"] == row["resposta"]
                        and old["fontes"] == row["fontes"]
                    ):
                        for field in ("fidelidade_0_a_2", "citacoes_corretas_s_n", "observacoes"):
                            row[field] = old.get(field, "")
            write_csv(review_path, human, list(human[0]))
            reviewed = sum(bool(row["fidelidade_0_a_2"]) for row in human)
            review_total = len(human)
    markdown = report(
        summary,
        comparisons,
        records,
        manifest["signature"]["mode"],
        reviewed,
        review_total,
    )
    if planned and len(records) != planned:
        markdown = (
            f"> Bateria parcial: {len(records)} de {planned} registros planejados.\n\n" + markdown
        )
    (out_dir / "relatorio.md").write_text(markdown, encoding="utf-8")
    return {
        "registros": len(records),
        "planejados": planned,
        "configuracoes": sorted({r["config"] for r in records}),
        "saida": str(out_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Avaliador da comparação controlada G3")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--gabarito", type=Path, default=ROOT / "perguntas_gabarito.yaml")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    try:
        out_dir = args.out_dir or ROOT / "results" / args.run_dir.name
        print(json.dumps(evaluate(args.run_dir, args.gabarito, out_dir), ensure_ascii=False))
        return 0
    except Exception as exc:
        print(f"Falha no avaliador G3: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
