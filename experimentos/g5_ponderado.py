"""G5: recall@k original e ponderado por trechos essenciais, na baseline e no modo ativo.

Pergunta: o modo ativo (g5-configs/ativo.yaml) recupera melhor que a baseline
(g5-configs/baseline.yaml) os trechos essenciais para responder?

Métrica original: recall@k por trecho (todo relevante vale 1). Métrica modificada: cada trecho
essencial vale `PESO_ESSENCIAL` e cada complementar vale 1:

    recall ponderado = soma dos pesos dos relevantes recuperados / soma dos pesos dos relevantes

As duas configurações são executadas a partir dos próprios YAMLs, sobre o mesmo corpus e as
mesmas perguntas, com a geração substituída por um texto fixo.

O corpus é lido direto de `experimentos/g5-corpus/` e mantido em memória: o script não consulta o
banco, então o que estiver ingerido nele não altera o resultado.

    python experimentos/g5_ponderado.py [--gold arquivo.json] [--corpus pasta] [--out pasta]

Recortes sem perguntas no gabarito são omitidos e listados na saída e no manifesto.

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
from rag_lab.contracts import Chunk, Envelope
from rag_lab.ingestion import iter_document_chunks
from rag_lab.modules.base import Services
from rag_lab.pipeline import Pipeline

CONFIGS = {
    "baseline": "experimentos/g5-configs/baseline.yaml",
    "ativo": "experimentos/g5-configs/ativo.yaml",
}
PESO_ESSENCIAL = 2.0
PESOS_SENSIBILIDADE = [1.0, 2.0, 3.0, 5.0]
PROFILES = ["literal", "semantica", "composta"]


class CorpusStore:
    """Trechos de uma pasta mantidos em memória, na mesma ordem em que o banco os devolve."""

    def __init__(self, directory: Path, max_chars: int):
        chunks = [c for document in iter_document_chunks(directory, max_chars) for c in document]
        self.chunks = sorted(chunks, key=lambda c: (c.document_id, c.position))

    def all_chunks(self) -> list[Chunk]:
        return [c.model_copy(deep=True) for c in self.chunks]


def corpus_summary(directory: Path, store: CorpusStore) -> dict:
    """Quantidade e hash dos trechos efetivamente consultados (fonte, posição e texto)."""
    chunks = store.all_chunks()
    content = json.dumps([[c.source, c.position, c.text] for c in chunks], ensure_ascii=False)
    return {
        "diretorio": relative(directory),
        "documentos": sorted({c.source for c in chunks}),
        "trechos": len(chunks),
        "sha256": hashlib.sha256(content.encode()).hexdigest(),
    }


def relative(path: Path) -> str:
    path = path.resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def validate_gold(questions: list[dict], store: CorpusStore) -> None:
    """Falha antes de executar, dizendo o que corrigir no gabarito."""
    known = {label(c.model_dump()) for c in store.all_chunks()}
    errors = []
    for q in questions:
        missing = [key for key in ("id", "perfil", "pergunta", "relevantes") if key not in q]
        if missing:
            errors.append(f"{q.get('id', '(sem id)')}: faltam os campos {', '.join(missing)}")
            continue
        relevant, essential = set(q["relevantes"]), set(q.get("essenciais", []))
        if relevant and not essential:
            errors.append(f"{q['id']}: pergunta com resposta precisa de `essenciais`")
        if essential - relevant:
            errors.append(
                f"{q['id']}: `essenciais` fora de `relevantes`: {sorted(essential - relevant)}"
            )
        if relevant - known:
            errors.append(f"{q['id']}: trechos ausentes do corpus: {sorted(relevant - known)}")
    if not errors and not any(q["relevantes"] for q in questions):
        errors.append("nenhuma pergunta com trechos relevantes: não há recall a calcular")
    if errors:
        raise SystemExit("Gabarito inválido:\n  " + "\n  ".join(errors))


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
    """Recortes das perguntas com resposta: todas, metade de teste e cada perfil.

    Recortes sem nenhuma pergunta ficam de fora (ver `omitted_scopes`).
    """
    answered = [q for q in questions if q["relevantes"]]
    test = {q["id"] for q in split_questions(questions)[1]}
    every = {
        "todas": answered,
        "teste": [q for q in answered if q["id"] in test],
        **{p: [q for q in answered if q["perfil"] == p] for p in PROFILES},
    }
    return {name: qs for name, qs in every.items() if qs}


def omitted_scopes(questions: list[dict]) -> list[str]:
    present = scopes(questions)
    return [name for name in ("todas", "teste", *PROFILES) if name not in present]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", default=str(ROOT / "experimentos/g5_gold.json"))
    parser.add_argument("--corpus", default=str(ROOT / "experimentos/g5-corpus"))
    parser.add_argument("--out", default=str(ROOT / "data/results/g5/ponderado"))
    args = parser.parse_args(argv)
    out_dir, gold_path = Path(args.out), Path(args.gold)
    questions = json.loads(gold_path.read_text(encoding="utf-8"))["perguntas"]
    corpus_dir = Path(args.corpus)
    settings_by_name = {name: load_settings(ROOT / path) for name, path in CONFIGS.items()}
    sizes = {s.pipeline.max_sentence_chars for s in settings_by_name.values()}
    if len(sizes) != 1:
        raise SystemExit("As configurações usam `max_sentence_chars` diferentes.")
    store = CorpusStore(corpus_dir, sizes.pop())
    validate_gold(questions, store)
    corpus = corpus_summary(corpus_dir, store)
    omitted = omitted_scopes(questions)
    manifest = {
        "data_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "codigo": {
            "commit": git("rev-parse", "HEAD"),
            "branch": git("branch", "--show-current"),
            "alteracoes_nao_commitadas": bool(git("status", "--porcelain")),
        },
        "hardware": {"cpu": cpu_name()},
        "gabarito": relative(gold_path),
        "gabarito_sha256": sha256(gold_path),
        "corpus": corpus,
        "perguntas": len(questions),
        "recortes_omitidos": omitted,
        "peso_essencial": PESO_ESSENCIAL,
        "peso_complementar": 1.0,
        "configs": {},
        "modelos": "nenhum (só BM25; geração e embeddings desativados)",
    }

    found: dict[str, dict[str, list[str]]] = {}
    for name, path in CONFIGS.items():
        settings = settings_by_name[name]
        pipeline = Pipeline(Services(settings, store, NoLLM()))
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
    if omitted:
        lines += ["", f"Recortes omitidos por não terem perguntas: {', '.join(omitted)}."]
    table = "\n".join(lines)
    (out_dir / "tabela.md").write_text(table + "\n", encoding="utf-8")
    summary = f"{corpus['trechos']} trechos, sha256 {corpus['sha256'][:12]}"
    print(f"Corpus: {corpus['diretorio']} ({summary})")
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
    if all(
        r["recall_baseline"] == r["recall_ativo"] == r["ponderado_baseline"] == r["ponderado_ativo"]
        for r in rows
    ):
        print("  nenhuma")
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
            for scope, qs in scopes(questions).items():
                if scope not in ("todas", "teste"):
                    continue
                base = mean_recall(found["baseline"], qs, weight)
                active = mean_recall(found["ativo"], qs, weight)
                writer.writerow([weight, scope, base, active, active - base])
                print(f"  {weight:g} {scope:<6} {base:.3f} {active:.3f} {active - base:+.3f}")

    (out_dir / "manifesto.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
