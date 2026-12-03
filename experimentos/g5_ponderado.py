"""G5: recall@k original e ponderado por trechos essenciais, na baseline e no modo ativo.

Pergunta: o modo ativo (g5-configs/ativo.yaml) recupera melhor que a baseline
(g5-configs/baseline.yaml) os trechos essenciais para responder?

Métrica original: recall@k por trecho (todo relevante vale 1). Métrica modificada: cada trecho
essencial vale `PESO_ESSENCIAL` e cada complementar vale 1:

    recall ponderado = soma dos pesos dos relevantes recuperados / soma dos pesos dos relevantes

As duas configurações são executadas a partir dos próprios YAMLs, sobre o mesmo corpus e as
mesmas perguntas, com a geração substituída por um texto fixo.

    export DATABASE_URL=... RAG_TAG_CLASSIFIER=terms
    rag-lab --config experimentos/g5-configs/baseline.yaml ingest experimentos/g5-corpus
    python experimentos/g5_ponderado.py

Saída em data/results/g5/ponderado/ (ignorada pelo Git): manifesto.json, <config>/ com um
envelope por pergunta, tabela.md, perguntas.csv e sensibilidade_pesos.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from datetime import UTC, datetime
from pathlib import Path

from g5_bm25 import ROOT, NoLLM, cpu_name, git, label
from g5_topk import split_questions

from rag_lab.config import load_settings
from rag_lab.contracts import Envelope
from rag_lab.modules.base import Services
from rag_lab.pipeline import Pipeline
from rag_lab.storage import PostgresStore

CONFIGS = {
    "baseline": "experimentos/g5-configs/baseline.yaml",
    "ativo": "experimentos/g5-configs/ativo.yaml",
}
PESO_ESSENCIAL = 2.0
PESOS_SENSIBILIDADE = [1.0, 2.0, 3.0, 5.0]
PROFILES = ["literal", "semantica", "composta"]


def weighted_recall(
    found: list[str], relevant: list[str], essential: list[str], weight: float = PESO_ESSENCIAL
) -> float:
    """Com `weight=1` é o recall por trecho original."""
    weights = {item: weight if item in essential else 1.0 for item in relevant}
    return sum(weights[item] for item in set(found) & set(weights)) / sum(weights.values())


def mean_recall(found: dict[str, list[str]], questions: list[dict], weight: float) -> float:
    return statistics.mean(
        weighted_recall(found[q["id"]], q["relevantes"], q["essenciais"], weight) for q in questions
    )


def scopes(questions: list[dict]) -> dict[str, list[dict]]:
    """Recortes das perguntas com resposta: todas, metade de teste e cada perfil."""
    answered = [q for q in questions if q["relevantes"]]
    test = {q["id"] for q in split_questions(questions)[1]}
    return {
        "todas": answered,
        "teste": [q for q in answered if q["id"] in test],
        **{p: [q for q in answered if q["perfil"] == p] for p in PROFILES},
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", default=str(ROOT / "experimentos/g5_gold.json"))
    parser.add_argument("--out", default=str(ROOT / "data/results/g5/ponderado"))
    args = parser.parse_args()
    out_dir, gold_path = Path(args.out), Path(args.gold)
    questions = json.loads(gold_path.read_text(encoding="utf-8"))["perguntas"]
    manifest = {
        "data_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "codigo": {
            "commit": git("rev-parse", "HEAD"),
            "branch": git("branch", "--show-current"),
            "alteracoes_nao_commitadas": bool(git("status", "--porcelain")),
        },
        "hardware": {"cpu": cpu_name()},
        "gabarito_sha256": sha256(gold_path),
        "peso_essencial": PESO_ESSENCIAL,
        "peso_complementar": 1.0,
        "configs": {},
        "modelos": "nenhum (só BM25; geração e embeddings desativados)",
    }

    found: dict[str, dict[str, list[str]]] = {}
    for name, path in CONFIGS.items():
        settings = load_settings(ROOT / path)
        pipeline = Pipeline(Services(settings, PostgresStore(settings.database_url), NoLLM()))
        folder = out_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        found[name] = {}
        for q in questions:
            envelope = pipeline.run(
                Envelope(question=q["pergunta"], attributes={"grupo": "G5", "experimento": name})
            ).model_dump(mode="json")
            (folder / f"{q['id']}.json").write_text(
                json.dumps(envelope, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            found[name][q["id"]] = [label(e) for e in envelope["evidence"]]
        manifest["configs"][name] = {
            "arquivo": path,
            "sha256": sha256(ROOT / path),
            "top_k": settings.pipeline.top_k,
            "bm25": settings.modules["bm25"].model_dump(),
        }

    lines = [
        "| perguntas | n | recall@5 baseline | recall@5 ativo | Δ | "
        "ponderado baseline | ponderado ativo | Δ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for scope, qs in scopes(questions).items():
        cells = []
        for weight in (1.0, PESO_ESSENCIAL):
            base = mean_recall(found["baseline"], qs, weight)
            active = mean_recall(found["ativo"], qs, weight)
            cells += [f"{base:.3f}", f"{active:.3f}", f"{active - base:+.3f}"]
        lines.append(f"| {scope} | {len(qs)} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    (out_dir / "tabela.md").write_text(table + "\n", encoding="utf-8")
    print(table)

    answered = scopes(questions)["todas"]
    rows = []
    for q in answered:
        row = {"pergunta": q["id"], "perfil": q["perfil"]}
        for name in CONFIGS:
            ids = found[name][q["id"]]
            row[f"recall_{name}"] = weighted_recall(ids, q["relevantes"], q["essenciais"], 1.0)
            row[f"ponderado_{name}"] = weighted_recall(ids, q["relevantes"], q["essenciais"])
            row[f"evidencias_{name}"] = " ".join(ids)
        rows.append(row)
    with (out_dir / "perguntas.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("\nPerguntas em que alguma métrica difere:")
    for r in rows:
        values = [r[k] for k in r if k.startswith(("recall_", "ponderado_"))]
        if len(set(values)) > 1 and (
            r["recall_baseline"] != r["recall_ativo"]
            or r["recall_baseline"] != r["ponderado_baseline"]
        ):
            print(
                f"  {r['pergunta']}: recall {r['recall_baseline']:.2f} → {r['recall_ativo']:.2f}; "
                f"ponderado {r['ponderado_baseline']:.2f} → {r['ponderado_ativo']:.2f}"
            )

    with (out_dir / "sensibilidade_pesos.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["peso_essencial", "perguntas", "baseline", "ativo", "delta"])
        print("\nPeso do essencial (todas e teste): baseline, ativo, Δ")
        for weight in PESOS_SENSIBILIDADE:
            for scope in ("todas", "teste"):
                qs = scopes(questions)[scope]
                base = mean_recall(found["baseline"], qs, weight)
                active = mean_recall(found["ativo"], qs, weight)
                writer.writerow([weight, scope, base, active, active - base])
                print(f"  {weight:g} {scope:<6} {base:.3f} {active:.3f} {active - base:+.3f}")

    (out_dir / "manifesto.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
