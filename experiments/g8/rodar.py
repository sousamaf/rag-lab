"""G8 · Experimento sem reranking × reranking lexical × reranking com cross-encoder.

Compara, com a mesma busca e os mesmos candidatos, três variantes que diferem só no
reranking:

- B0: só a busca (BM25 ou TF-IDF), reranking desligado (bypass no trace);
- R1: reranking lexical, a referência original do laboratório;
- R2: reranking com cross-encoder, a técnica do G8.

Cada pergunta passa pelo orquestrador real (`Pipeline.run`). O LLM de geração é
substituído por um stub, porque o reranking só decide a ordem dos trechos: o que se
mede é onde o trecho certo fica. Usa o corpus e o gabarito do G7 (experiments/g7,
CC-BY-4.0) e um esquema descartável por rodada no banco `rag_g8`.

Uso (na raiz do repositório; ver experiments/g8/README.md):
    uv sync --frozen --extra dev --extra rerank
    uv run python experiments/g8/rodar.py
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import subprocess
import sys
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

import psycopg
import yaml
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rag_lab.config import RETRIEVER_NAMES, Settings, load_settings  # noqa: E402
from rag_lab.contracts import Envelope  # noqa: E402
from rag_lab.modules.base import Services  # noqa: E402
from rag_lab.pipeline import Pipeline  # noqa: E402

G8_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIGS = (
    ("B0", G8_DIR / "configs" / "b0_sem_reranking.yaml"),
    ("R1", G8_DIR / "configs" / "r1_lexical.yaml"),
    ("R2", G8_DIR / "configs" / "r2_cross_encoder.yaml"),
)
DEFAULT_GOLD = REPO_ROOT / "experiments" / "g7" / "perguntas_gabarito.yaml"
DEFAULT_CORPUS = REPO_ROOT / "experiments" / "g7" / "corpus"
DEFAULT_OUT = G8_DIR / "results"
DEFAULT_KS = (1, 3, 5, 10)
DEFAULT_RETRIEVERS = ("bm25", "tfidf")
DEFAULT_POOLS = (6, 12, 24)
ANSWERABLE_PROFILES = ("literal", "semantica", "composta")
STUB_ANSWER = "(resposta não gerada: o experimento do G8 avalia só a ordem dos trechos)"


# --------------------------------------------------------------------------- gabarito


@dataclass
class Question:
    id: str
    perfil: str
    pergunta: str
    responder: bool
    documentos: list[str] = field(default_factory=list)
    trechos: list[dict[str, str]] = field(default_factory=list)


def load_gold(path: Path) -> list[Question]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [
        Question(
            id=item["id"],
            perfil=item["perfil"],
            pergunta=item["pergunta"],
            responder=bool(item["responder"]),
            documentos=list(item.get("documentos_relevantes") or []),
            trechos=[
                {"fonte": t["fonte"], "trecho": t["trecho"]}
                for t in item.get("trechos_relevantes") or []
            ],
        )
        for item in data["perguntas"]
    ]


def file_sha256_lf(path: Path) -> str:
    """Hash independente de CRLF/LF: o mesmo arquivo dá o mesmo hash no Windows e no Linux."""
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# --------------------------------------------------------------------------- métricas


def normalize_text(text: str) -> str:
    """Minúsculas, sem acentos e com espaços colapsados (mesmo critério do G6 e do G7)."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(without_accents.split())


def chunk_matches(chunk: dict[str, Any], snippet: dict[str, str]) -> bool:
    """O chunk corresponde ao trecho do gabarito se for da mesma fonte e contiver o texto."""
    if snippet.get("fonte") and chunk.get("source") != snippet["fonte"]:
        return False
    target = normalize_text(snippet.get("trecho", ""))
    return bool(target) and target in normalize_text(chunk.get("text", ""))


def log_weight(rank: int) -> float:
    """Peso da posição na métrica modificada: 1 no 1º lugar, 0,63 no 2º, 0,39 no 5º."""
    return 1.0 / math.log2(rank + 1)


def uniform_weight(rank: int) -> float:
    """Todas as posições valem 1: com este peso, a métrica modificada é o recall@k original."""
    return 1.0


def position_weighted_recall(
    ranks: list[int], total: int, k: int, weight: Callable[[int], float] = log_weight
) -> float:
    """Recall@k ponderado por posição (métrica modificada do G8).

    O recall@k original conta 1 para cada trecho relevante entre os k primeiros, em qualquer
    posição. Aqui, um trecho relevante na posição p <= k conta `weight(p)`, e o total é dividido
    pelo melhor valor possível: os `total` trechos relevantes nas primeiras posições.

        recall_pos@k = soma de weight(p) dos relevantes com p <= k / soma de weight(i), i = 1..total

    Com `weight = uniform_weight`, a fórmula se reduz a (relevantes no top k) / total.
    """
    if not total:
        return 0.0
    ideal = sum(weight(i) for i in range(1, total + 1))
    return sum(weight(r) for r in ranks if r <= k) / ideal


def ranking_metrics(
    ranking: list[dict[str, Any]], question: Question, ks: tuple[int, ...]
) -> dict[str, Any]:
    """Métricas por trecho (recall@k, recall@k por posição, hit@1, MRR, 1ª posição) e por
    documento (recall@k)."""
    covered_at: dict[int, int] = {}
    for rank, chunk in enumerate(ranking, start=1):
        for index, snippet in enumerate(question.trechos):
            if index not in covered_at and chunk_matches(chunk, snippet):
                covered_at[index] = rank
    first_rank = min(covered_at.values(), default=None)
    total = len(question.trechos)
    metrics: dict[str, Any] = {
        f"recall@{k}": (sum(1 for r in covered_at.values() if r <= k) / total) if total else 0.0
        for k in ks
    }
    for k in ks:
        metrics[f"recall_pos@{k}"] = position_weighted_recall(list(covered_at.values()), total, k)
    # Posição de cada trecho do gabarito, na ordem do gabarito (None: fora da lista).
    metrics["relevant_ranks"] = [covered_at.get(i) for i in range(total)]
    documents = set(question.documentos)
    for k in ks:
        found = {chunk["source"] for chunk in ranking[:k]} & documents
        metrics[f"doc_recall@{k}"] = len(found) / len(documents) if documents else 0.0
    # Cobertura: trechos relevantes em qualquer posição da lista. É o teto do reranking.
    metrics["cobertura"] = len(covered_at) / total if total else 0.0
    metrics["hit@1"] = 1.0 if first_rank == 1 else 0.0
    metrics["mrr"] = 1.0 / first_rank if first_rank else 0.0
    metrics["first_rank"] = first_rank
    return metrics


# --------------------------------------------------------------------------- configurações


def without_reranking(settings: Settings) -> dict[str, Any]:
    """A configuração sem nada do reranking: o que deve ser igual entre B0, R1 e R2."""
    data = settings.model_dump(exclude={"reranking"})
    data["modules"].pop("reranking")
    return data


def check_variants(variants: list[tuple[str, Settings]]) -> None:
    """Uma técnica por vez: as variantes só podem diferir no reranking."""
    (base_name, base), *others = variants
    if base.modules["reranking"].enabled:
        raise SystemExit(f"{base_name} é o baseline: deixe modules.reranking desligado.")
    strategies = {"R1": "lexical", "R2": "cross_encoder"}
    for name, settings in others:
        if without_reranking(settings) != without_reranking(base):
            raise SystemExit(f"{name} deve ser idêntico ao {base_name}, exceto pelo reranking.")
        if not settings.modules["reranking"].enabled:
            raise SystemExit(f"{name} deve ligar modules.reranking.")
        if settings.reranking.strategy != strategies[name]:
            raise SystemExit(f"{name} deve usar reranking.strategy={strategies[name]}.")


def configure(settings: Settings, retriever: str, pool: int) -> Settings:
    """Liga um único recuperador e entrega ao orquestrador todos os `pool` candidatos.

    top_k = candidate_k e um orçamento de contexto folgado fazem `build_context` manter a
    lista inteira, na ordem final. Cortar essa lista em k equivale a rodar com top_k = k.
    """
    data = settings.model_dump()
    for name in RETRIEVER_NAMES:
        data["modules"][name]["enabled"] = name == retriever
    data["pipeline"].update(top_k=pool, candidate_k=pool, max_context_chars=100000)
    return Settings.model_validate(data)


# --------------------------------------------------------------------------- execução


class StubProviders:
    """Substitui o LLM de geração; a busca lexical e o reranking não usam providers."""

    embedding_key = "g8-sem-embedding"

    def chat(self, system: str, user: str) -> str:
        return STUB_ANSWER

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("O experimento do G8 não usa embeddings: ligue só bm25 ou tfidf.")


def run_question(pipeline: Pipeline, question: str) -> tuple[dict[str, Any], float]:
    start = perf_counter()
    envelope = pipeline.run(Envelope(question=question)).model_dump(mode="json")
    return envelope, (perf_counter() - start) * 1000


def reranking_step(envelope: dict[str, Any]) -> dict[str, Any]:
    return next(step for step in envelope["trace"] if step["module"] == "reranking")


def evaluate_variant(
    label: dict[str, Any],
    settings: Settings,
    store: Any,
    questions: list[Question],
    ks: tuple[int, ...],
    repeats: int,
) -> list[dict[str, Any]]:
    """Roda cada pergunta pelo orquestrador e devolve um registro por pergunta."""
    pipeline = Pipeline(Services(settings, store, StubProviders()))
    reranking_enabled = settings.modules["reranking"].enabled
    expected_status = "executed" if reranking_enabled else "bypass"
    records = []
    for question in questions:
        envelope, rerank_times, total_times = None, [], []
        for _ in range(max(1, repeats)):
            envelope, total_ms = run_question(pipeline, question.pergunta)
            step = reranking_step(envelope)
            if step["status"] != expected_status:
                raise SystemExit(
                    f"{label['variant']}: o trace mostra reranking '{step['status']}', "
                    f"esperado '{expected_status}'."
                )
            rerank_times.append(step["duration_ms"])
            total_times.append(total_ms)
        ranking = envelope["evidence"]
        if any(("reranking" in item["scores"]) != reranking_enabled for item in ranking):
            raise SystemExit(f"{label['variant']}: scores['reranking'] não confere com o trace.")
        telemetry = envelope["attributes"].get("reranking") or {}
        record: dict[str, Any] = {
            **label,
            "id": question.id,
            "perfil": question.perfil,
            "responder": question.responder,
            "top1_score": ranking[0]["scores"].get("reranking", ranking[0]["score"])
            if ranking
            else None,
            "reranking_ms": statistics.median(rerank_times),
            "pipeline_ms": statistics.median(total_times),
            "scoring_ms": telemetry.get("scoring_ms"),
            "ranking": [
                {"id": r["id"], "source": r["source"], "position": r["position"]} for r in ranking
            ],
        }
        if question.responder:
            record.update(ranking_metrics(ranking, question, ks))
        records.append(record)
    return records


def warm_up(settings: Settings, store: Any, questions: list[Question]) -> float | None:
    """Carrega o cross-encoder na primeira consulta que recupera candidatos."""
    if settings.reranking.strategy != "cross_encoder":
        return None
    pipeline = Pipeline(Services(settings, store, StubProviders()))
    for question in questions:
        envelope, _ = run_question(pipeline, question.pergunta)
        telemetry = envelope["attributes"]["reranking"]
        if telemetry["candidates"]:
            return telemetry["load_ms"]
    return None


# --------------------------------------------------------------------------- resumo e tabelas


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def group_key(record: dict[str, Any]) -> tuple[str, int, str]:
    return record["retriever"], record["pool"], record["variant"]


def summarize(records: list[dict[str, Any]], ks: tuple[int, ...]) -> dict[str, Any]:
    """Médias por recuperador, tamanho da lista de candidatos e variante."""
    metric_names = (
        [f"recall@{k}" for k in ks]
        + [f"recall_pos@{k}" for k in ks]
        + [f"doc_recall@{k}" for k in ks]
        + ["cobertura", "hit@1", "mrr"]
    )
    summary: dict[str, Any] = {}
    for key in dict.fromkeys(group_key(r) for r in records):
        rows = [r for r in records if group_key(r) == key]
        answerable = [r for r in rows if r["responder"]]
        unanswerable = [r for r in rows if not r["responder"]]
        summary["/".join(map(str, key))] = {
            "retriever": key[0],
            "pool": key[1],
            "variant": key[2],
            "geral": {m: _mean([r[m] for r in answerable]) for m in metric_names},
            "por_perfil": {
                perfil: {
                    m: _mean([r[m] for r in answerable if r["perfil"] == perfil])
                    for m in metric_names
                }
                for perfil in ANSWERABLE_PROFILES
                if any(r["perfil"] == perfil for r in answerable)
            },
            "top1_com_resposta": _mean(
                [r["top1_score"] for r in answerable if r["top1_score"] is not None]
            ),
            "top1_sem_resposta": _mean(
                [r["top1_score"] for r in unanswerable if r["top1_score"] is not None]
            ),
            "reranking_mediana_ms": statistics.median([r["reranking_ms"] for r in rows]),
            "pipeline_mediana_ms": statistics.median([r["pipeline_ms"] for r in rows]),
        }
    return summary


def worsened(records: list[dict[str, Any]], base: str = "B0") -> list[dict[str, Any]]:
    """Perguntas em que o reranking empurrou o 1º trecho relevante para baixo."""
    by_key = {(*group_key(r), r["id"]): r for r in records if r["responder"]}
    cases = []
    for (retriever, pool, variant, question_id), record in by_key.items():
        if variant == base:
            continue
        before = by_key[(retriever, pool, base, question_id)]["first_rank"]
        after = record["first_rank"]
        if before and (after is None or after > before):
            cases.append(
                {
                    "retriever": retriever,
                    "pool": pool,
                    "variant": variant,
                    "id": question_id,
                    "perfil": record["perfil"],
                    "antes": before,
                    "depois": after,
                }
            )
    return cases


def _fmt(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _delta(value: float | None, base: float | None) -> str:
    return "—" if value is None or base is None else f"{value - base:+.3f}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def _ranks(ranks: list[int | None]) -> str:
    return ", ".join(str(r) if r else "—" for r in ranks) or "—"


def metric_tables(
    summary: dict[str, Any],
    records: list[dict[str, Any]],
    retrievers: tuple[str, ...],
    main_pool: int,
    variants: list[str],
    k: int,
) -> list[str]:
    """T9 e T10: recall@k original × ponderado por posição, no geral e por pergunta."""
    base = variants[0]
    original, modified = f"recall@{k}", f"recall_pos@{k}"
    lines = [
        "",
        f"## T9 · Métrica original × modificada (candidate_k = {main_pool})",
        "",
        f"`{original}` conta 1 por trecho relevante no top {k}; `{modified}` pesa cada um por",
        "1/log2(posição + 1) e divide pelo melhor valor possível.",
        "",
    ]
    rows = []
    for retriever in retrievers:
        base_row = summary[f"{retriever}/{main_pool}/{base}"]["geral"]
        for v in variants:
            row = summary[f"{retriever}/{main_pool}/{v}"]["geral"]
            rows.append(
                [
                    retriever,
                    v,
                    _fmt(row.get(original)),
                    _delta(row.get(original), base_row.get(original)),
                    _fmt(row.get(modified)),
                    _delta(row.get(modified), base_row.get(modified)),
                ]
            )
    lines += _table(
        ["Busca", "Variante", original, f"Δ vs {base}", modified, f"Δ vs {base}"], rows
    )

    other = variants[-1]
    lines += [
        "",
        f"## T10 · Perguntas em que a métrica modificada muda a leitura de {base} × {other}",
        "",
        f"Perguntas em que a variação do `{modified}` de {base} para {other} difere da variação",
        f"do `{original}`. Posições: lugar de cada trecho do gabarito na lista final",
        "(— = fora da lista de candidatos).",
        "",
    ]
    by_key = {(*group_key(r), r["id"]): r for r in records if r["responder"]}
    rows = []
    for (retriever, pool, variant, question_id), b in by_key.items():
        if pool != main_pool or variant != base:
            continue
        t = by_key[(retriever, pool, other, question_id)]
        d_orig, d_mod = t[original] - b[original], t[modified] - b[modified]
        if abs(d_orig - d_mod) < 1e-9:
            continue
        rows.append(
            [
                retriever,
                question_id,
                b["perfil"],
                _ranks(b["relevant_ranks"]),
                _ranks(t["relevant_ranks"]),
                f"{d_orig:+.3f}",
                f"{d_mod:+.3f}",
            ]
        )
    if rows:
        lines += _table(
            [
                "Busca",
                "Pergunta",
                "Perfil",
                f"posições {base}",
                f"posições {other}",
                f"Δ {original}",
                f"Δ {modified}",
            ],
            rows,
        )
    else:
        lines.append("Nenhuma: as duas métricas mudaram igualmente em todas as perguntas.")
    return lines


def markdown_tables(
    summary: dict[str, Any],
    records: list[dict[str, Any]],
    ks: tuple[int, ...],
    retrievers: tuple[str, ...],
    pools: tuple[int, ...],
    main_pool: int,
    variants: list[str],
    load_ms: float | None,
) -> str:
    base, others = variants[0], variants[1:]

    def s(retriever: str, variant: str, pool: int = main_pool) -> dict[str, Any]:
        return summary[f"{retriever}/{pool}/{variant}"]

    lines = [f"## T1 · recall@k por trecho (candidate_k = {main_pool})", ""]
    rows = []
    for retriever in retrievers:
        for k in ks:
            b = s(retriever, base)["geral"][f"recall@{k}"]
            row = [retriever, str(k), _fmt(b)]
            for v in others:
                value = s(retriever, v)["geral"][f"recall@{k}"]
                row += [_fmt(value), _delta(value, b)]
            rows.append(row)
    header = ["Busca", "top_k", base] + [h for v in others for h in (v, f"Δ {v}−{base}")]
    lines += _table(header, rows)

    lines += ["", "## T2 · MRR, hit@1 e recall@5 por documento", ""]
    rows = []
    for retriever in retrievers:
        for metric in ("mrr", "hit@1", "doc_recall@5", "cobertura"):
            if metric == "doc_recall@5" and 5 not in ks:
                continue
            rows.append(
                [retriever, metric] + [_fmt(s(retriever, v)["geral"][metric]) for v in variants]
            )
    lines += _table(["Busca", "Métrica"] + variants, rows)

    lines += ["", "## T3 · Por perfil de pergunta (recall@5 e MRR)", ""]
    rows = []
    for retriever in retrievers:
        for perfil in ANSWERABLE_PROFILES:
            if perfil not in s(retriever, base)["por_perfil"]:
                continue
            by_profile = [s(retriever, v)["por_perfil"][perfil] for v in variants]
            rows.append(
                [retriever, perfil]
                + [_fmt(p.get("recall@5")) for p in by_profile]
                + [_fmt(p["mrr"]) for p in by_profile]
            )
    header = ["Busca", "Perfil"] + [f"{v} r@5" for v in variants] + [f"{v} MRR" for v in variants]
    lines += _table(header, rows)

    lines += [
        "",
        "## T4 · Nota do 1º resultado: perguntas com × sem resposta na base",
        "",
        "Nota da etapa que decidiu a ordem: score da busca no B0, fração de palavras no R1,",
        "logit do cross-encoder no R2. As escalas não se comparam entre variantes.",
        "",
    ]
    rows = []
    for retriever in retrievers:
        for v in variants:
            row = s(retriever, v)
            with_answer, without = row["top1_com_resposta"], row["top1_sem_resposta"]
            rows.append(
                [retriever, v, _fmt(with_answer), _fmt(without), _delta(with_answer, without)]
            )
    lines += _table(["Busca", "Variante", "com resposta", "sem resposta", "diferença"], rows)

    lines += ["", "## T5 · Latência (mediana por pergunta, ms)", ""]
    rows = [
        [
            retriever,
            v,
            _fmt(s(retriever, v)["reranking_mediana_ms"], 1),
            _fmt(s(retriever, v)["pipeline_mediana_ms"], 1),
        ]
        for retriever in retrievers
        for v in variants
    ]
    lines += _table(["Busca", "Variante", "módulo reranking", "pipeline sem LLM"], rows)
    if load_ms is not None:
        lines += ["", f"Carga do cross-encoder (1ª pergunta do processo): {load_ms:.0f} ms."]

    lines += ["", f"## T6 · Posição do 1º trecho relevante (candidate_k = {main_pool})", ""]
    by_key = {(*group_key(r), r["id"]): r for r in records}
    question_ids = list(dict.fromkeys(r["id"] for r in records if r["responder"]))
    rows = []
    for question_id in question_ids:
        perfil = by_key[(retrievers[0], main_pool, base, question_id)]["perfil"]
        cells = [
            str(by_key[(retriever, main_pool, v, question_id)]["first_rank"] or "—")
            for retriever in retrievers
            for v in variants
        ]
        rows.append([question_id, perfil] + cells)
    header = ["Pergunta", "Perfil"] + [f"{r} {v}" for r in retrievers for v in variants]
    lines += _table(header, rows)

    if len(pools) > 1:
        lines += ["", "## T7 · Tamanho da lista de candidatos (candidate_k)", ""]
        lines += [
            "O reranking só reordena: um trecho que a busca não trouxe não pode subir.",
            "",
        ]
        rows = []
        for retriever in retrievers:
            for pool in pools:
                row = [retriever, str(pool), _fmt(s(retriever, base, pool)["geral"]["cobertura"])]
                for v in variants:
                    values = s(retriever, v, pool)
                    row += [_fmt(values["geral"].get("recall@5")), _fmt(values["geral"]["mrr"])]
                row.append(_fmt(s(retriever, variants[-1], pool)["reranking_mediana_ms"], 1))
                rows.append(row)
        header = (
            ["Busca", "candidate_k", "cobertura"]
            + [h for v in variants for h in (f"{v} r@5", f"{v} MRR")]
            + [f"{variants[-1]} ms"]
        )
        lines += _table(header, rows)

    lines += [
        "",
        f"## T8 · Casos em que o reranking piorou a posição (candidate_k = {main_pool})",
        "",
    ]
    cases = [c for c in worsened(records, base) if c["pool"] == main_pool]
    if cases:
        rows = [
            [
                c["retriever"],
                c["variant"],
                c["id"],
                c["perfil"],
                str(c["antes"]),
                str(c["depois"] or "fora da lista"),
            ]
            for c in cases
        ]
        lines += _table(["Busca", "Variante", "Pergunta", "Perfil", base, "depois"], rows)
    else:
        lines.append("Nenhum.")
    # Métrica original e modificada no corte que chega ao LLM (top_k = 5 do laboratório).
    k = 5 if 5 in ks else max(ks)
    lines += metric_tables(summary, records, retrievers, main_pool, variants, k)
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- banco e manifesto


def ensure_database(admin_url: str, name: str) -> str:
    """Prepara o banco dedicado e devolve sua conexão sem alterar a configuração do RAG."""
    with psycopg.connect(admin_url, autocommit=True, connect_timeout=5) as connection:
        if connection.execute("SELECT current_database()").fetchone()[0] == name:
            raise SystemExit("--database-name deve ser diferente do banco em DATABASE_URL.")
        connection.execute(
            "SELECT pg_advisory_lock(hashtext(%s))", (f"rag_lab.g8.database:{name}",)
        )
        exists = connection.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (name,)
        ).fetchone()
        if not exists:
            connection.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    return make_conninfo(admin_url, dbname=name)


@contextmanager
def isolated_schema(database_url: str) -> Iterator[str]:
    """Usa um esquema exclusivo da rodada, removido ao sair da execução."""
    schema_name = f"g8_{uuid4().hex}"
    schema = sql.Identifier(schema_name)
    options = conninfo_to_dict(database_url).get("options", "")
    search_path = f"-csearch_path={schema_name},public"
    run_url = make_conninfo(database_url, options=f"{options} {search_path}".strip())
    with psycopg.connect(database_url, connect_timeout=5) as connection:
        connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("rag_lab.g8.vector",))
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
    try:
        yield run_url
    finally:
        with psycopg.connect(database_url, connect_timeout=5) as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema))


def model_revision(model: str) -> str | None:
    """Commit do modelo no cache do Hugging Face, para registrar a versão exata usada."""
    try:
        from huggingface_hub import try_to_load_from_cache

        path = try_to_load_from_cache(model, "config.json")
        return Path(path).parent.name if isinstance(path, str) else None
    except Exception:  # noqa: BLE001 - manifesto é informativo; não interrompe o experimento
        return None


def library_versions() -> dict[str, str | None]:
    import importlib.metadata

    versions = {}
    for name in ("sentence-transformers", "torch", "transformers", "rank-bm25", "scikit-learn"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def manifest_path(path: Path) -> str:
    """Registra caminhos internos a partir da raiz do repositório, sempre com `/`.

    Assim o manifesto é o mesmo no Windows e no Linux.
    """
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        return resolved.relative_to(REPO_ROOT).as_posix()
    return str(path)


# --------------------------------------------------------------------------- CLI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--b0", type=Path, default=DEFAULT_CONFIGS[0][1], help="YAML sem reranking")
    parser.add_argument("--r1", type=Path, default=DEFAULT_CONFIGS[1][1], help="YAML lexical")
    parser.add_argument("--r2", type=Path, default=DEFAULT_CONFIGS[2][1], help="YAML cross-encoder")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--database-name", default="rag_g8", help="banco dedicado do experimento")
    parser.add_argument(
        "--retrievers", nargs="+", default=list(DEFAULT_RETRIEVERS), choices=("bm25", "tfidf")
    )
    parser.add_argument(
        "--pools",
        type=int,
        nargs="+",
        default=list(DEFAULT_POOLS),
        help="valores de candidate_k; o do YAML é o principal",
    )
    parser.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS))
    parser.add_argument("--repeats", type=int, default=3, help="repetições para medir latência")
    parser.add_argument("--skip-r2", action="store_true", help="não roda o cross-encoder")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ks = tuple(sorted(set(args.ks)))
    retrievers = tuple(dict.fromkeys(args.retrievers))
    paths = [("B0", args.b0), ("R1", args.r1)] + ([] if args.skip_r2 else [("R2", args.r2)])
    variants = [(name, load_settings(path)) for name, path in paths]
    check_variants(variants)
    base = variants[0][1]
    main_pool = base.pipeline.candidate_k
    pools = tuple(sorted({*args.pools, main_pool}))
    if max(ks) > main_pool:
        raise SystemExit("O maior top_k não pode passar de pipeline.candidate_k do YAML.")

    from rag_lab.ingestion import ingest_directory
    from rag_lab.storage import PostgresStore

    questions = load_gold(args.gold)
    database_url = ensure_database(base.database_url, args.database_name)
    records: list[dict[str, Any]] = []
    load_ms = None
    with isolated_schema(database_url) as run_url:
        store = PostgresStore(run_url)
        print(f"Ingerindo {args.corpus} em um esquema novo no banco {args.database_name}...")
        start = perf_counter()
        ingest_settings = configure(base, retrievers[0], main_pool)
        ingested = ingest_directory(
            args.corpus, ingest_settings, store, StubProviders(), config_path=args.b0
        )
        ingest_seconds = perf_counter() - start
        for _, settings in variants:
            if (
                settings.reranking.strategy == "cross_encoder"
                and settings.modules["reranking"].enabled
            ):
                print(f"Carregando o cross-encoder {settings.reranking.model}...")
                load_ms = warm_up(
                    configure(settings, retrievers[0], main_pool), store, questions
                )
        for retriever in retrievers:
            for pool in pools:
                for name, settings in variants:
                    print(f"Avaliando {retriever} · candidate_k={pool} · {name}...")
                    label = {"retriever": retriever, "pool": pool, "variant": name}
                    records += evaluate_variant(
                        label,
                        configure(settings, retriever, pool),
                        store,
                        questions,
                        ks,
                        args.repeats,
                    )

    names = [name for name, _ in variants]
    summary = summarize(records, ks)
    tables = markdown_tables(summary, records, ks, retrievers, pools, main_pool, names, load_ms)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}-{uuid4().hex[:8]}"
    out_dir = args.out / run_id
    out_dir.mkdir(parents=True)
    cross = next((s for _, s in variants if s.reranking.strategy == "cross_encoder"), None)
    manifest = {
        "run_id": run_id,
        "date_utc": timestamp,
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "libraries": library_versions(),
        "database_name": args.database_name,
        "variants": {
            name: {
                "config": manifest_path(path),
                "reranking_enabled": settings.modules["reranking"].enabled,
                "reranking": settings.reranking.model_dump(),
            }
            for (name, settings), (_, path) in zip(variants, paths, strict=True)
        },
        "cross_encoder_model": cross.reranking.model if cross else None,
        "cross_encoder_revision": model_revision(cross.reranking.model) if cross else None,
        "cross_encoder_load_ms": load_ms,
        "retrievers": list(retrievers),
        "pools": list(pools),
        "main_pool": main_pool,
        "ks": list(ks),
        "repeats": args.repeats,
        "generation": "stub (o LLM não é chamado)",
        "gold": manifest_path(args.gold),
        "gold_sha256_lf": file_sha256_lf(args.gold),
        "questions": len(questions),
        "documents": len(ingested["documents"]),
        "chunks": ingested["total_chunks"],
        "ingest_seconds": round(ingest_seconds, 2),
    }
    (out_dir / "resultado.json").write_text(
        json.dumps(
            {
                "manifest": manifest,
                "summary": summary,
                "pioras": worsened(records, names[0]),
                "records": records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    header = (
        f"# G8 · Resultados ({run_id})\n\n"
        f"{len(questions)} perguntas · {ingested['total_chunks']} trechos · "
        f"busca: {', '.join(retrievers)} · candidate_k principal = {main_pool}\n"
        + (f"Cross-encoder `{cross.reranking.model}`\n\n" if cross else "\n")
    )
    (out_dir / "tabelas.md").write_text(header + tables, encoding="utf-8")
    print(header + tables)
    print(f"Resultados salvos em {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
