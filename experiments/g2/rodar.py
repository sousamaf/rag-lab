"""G2 · Experimento pergunta direta × HyDE na busca vetorial.

Compara, no orquestrador real (`Pipeline.run`), duas configurações que só diferem pelo
switch `modules.hyde`:

- B0: Embedding busca apenas com a pergunta (HyDE em bypass no trace);
- H1: o HyDE gera um documento hipotético com o LLM e o Embedding busca com a pergunta
  E com esse documento; os dois rankings são unidos pelo melhor cosseno (`add_ranking`).

Como diagnóstico (fora do pipeline), o script também busca SÓ com o documento hipotético
gerado no H1 (variante HDOC), para separar o efeito do documento do efeito da união.

A geração final é trocada por um stub: o experimento mede a recuperação, não a resposta.
Usa o corpus e o gabarito do G7 (experiments/g7, CC-BY-4.0) e um esquema descartável no
banco `rag_g2`.

Métrica original: recall@5 por trecho (todos os trechos valem o mesmo, posição ignorada).
Métrica modificada: recall@5 ponderado e descontado (nDCG@5 graduado): trecho essencial
vale 2, complementar vale 1, e cada um é dividido por log2(posição + 1); o total é
normalizado pelo melhor ranking possível.

Uso (na raiz do repositório; ver experiments/g2/README.md):
    uv run python experiments/g2/rodar.py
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
from collections.abc import Iterator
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

from rag_lab.config import Settings, load_settings  # noqa: E402
from rag_lab.contracts import Envelope  # noqa: E402
from rag_lab.modules.base import Services  # noqa: E402
from rag_lab.pipeline import Pipeline  # noqa: E402

G2_DIR = Path(__file__).resolve().parent
DEFAULT_B0 = G2_DIR / "configs" / "b0_pergunta.yaml"
DEFAULT_H1 = G2_DIR / "configs" / "h1_hyde.yaml"
DEFAULT_GOLD = REPO_ROOT / "experiments" / "g7" / "perguntas_gabarito.yaml"
DEFAULT_CORPUS = REPO_ROOT / "experiments" / "g7" / "corpus"
DEFAULT_OUT = G2_DIR / "results"
DEFAULT_KS = (1, 3, 5, 10)
MAIN_K = 5
ANSWERABLE_PROFILES = ("literal", "semantica", "composta")
GAIN_ESSENTIAL = 2.0
GAIN_COMPLEMENTARY = 1.0
# Prompt de sistema da geração final em rag_lab.pipeline; usado para trocá-la pelo stub.
GENERATION_PREFIX = "Você é um assistente didático"
GENERATION_STUB = "[geração desativada no experimento G2]"


# --------------------------------------------------------------------------- gabarito


@dataclass
class Question:
    id: str
    perfil: str
    pergunta: str
    responder: bool
    trechos: list[dict[str, Any]] = field(default_factory=list)


def load_gold(path: Path) -> list[Question]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [
        Question(
            id=item["id"],
            perfil=item["perfil"],
            pergunta=item["pergunta"],
            responder=bool(item["responder"]),
            trechos=[
                {
                    "fonte": t["fonte"],
                    "trecho": t["trecho"],
                    "essencial": bool(t.get("essencial", True)),
                }
                for t in item.get("trechos_relevantes") or []
            ],
        )
        for item in data["perguntas"]
    ]


def file_sha256_lf(path: Path) -> str:
    """Hash independente de CRLF/LF (mesmo valor no Windows e no Linux)."""
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# --------------------------------------------------------------------------- métricas


def normalize_text(text: str) -> str:
    """Minúsculas, sem acentos e com espaços colapsados (mesmo critério do G6, G7 e G8)."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(without_accents.split())


def chunk_matches(chunk: dict[str, Any], snippet: dict[str, Any]) -> bool:
    """O chunk corresponde ao trecho do gabarito se for da mesma fonte e contiver o texto."""
    if snippet.get("fonte") and chunk.get("source") != snippet["fonte"]:
        return False
    target = normalize_text(snippet.get("trecho", ""))
    return bool(target) and target in normalize_text(chunk.get("text", ""))


def snippet_gain(snippet: dict[str, Any]) -> float:
    return GAIN_ESSENTIAL if snippet.get("essencial", True) else GAIN_COMPLEMENTARY


def first_ranks(ranking: list[dict[str, Any]], snippets: list[dict[str, Any]]) -> dict[int, int]:
    """Posição (1-based) em que cada trecho do gabarito aparece pela primeira vez."""
    covered: dict[int, int] = {}
    for rank, chunk in enumerate(ranking, start=1):
        for index, snippet in enumerate(snippets):
            if index not in covered and chunk_matches(chunk, snippet):
                covered[index] = rank
    return covered


def graded_ndcg(covered: dict[int, int], snippets: list[dict[str, Any]], k: int) -> float:
    """Métrica modificada: recall@k ponderado por essencialidade e descontado pela posição.

    DCG = soma, para cada trecho relevante encontrado até a posição k, de
    ganho / log2(posição + 1), com ganho 2 (essencial) ou 1 (complementar).
    O ideal coloca os trechos de maior ganho nas primeiras posições.
    """
    dcg = sum(
        snippet_gain(snippets[i]) / math.log2(rank + 1) for i, rank in covered.items() if rank <= k
    )
    ideal_gains = sorted((snippet_gain(s) for s in snippets), reverse=True)[:k]
    idcg = sum(g / math.log2(pos + 1) for pos, g in enumerate(ideal_gains, start=1))
    return dcg / idcg if idcg else 0.0


def ranking_metrics(
    ranking: list[dict[str, Any]], snippets: list[dict[str, Any]], ks: tuple[int, ...]
) -> dict[str, Any]:
    """recall@k (original), nDCG@k graduado (modificada), hit@1, MRR e 1ª posição."""
    covered = first_ranks(ranking, snippets)
    total = len(snippets)
    first_rank = min(covered.values(), default=None)
    metrics: dict[str, Any] = {}
    for k in ks:
        metrics[f"recall@{k}"] = (
            sum(1 for r in covered.values() if r <= k) / total if total else 0.0
        )
        metrics[f"ndcg@{k}"] = graded_ndcg(covered, snippets, k)
    metrics["hit@1"] = 1.0 if first_rank == 1 else 0.0
    metrics["mrr"] = 1.0 / first_rank if first_rank else 0.0
    metrics["first_rank"] = first_rank
    metrics["ranks_by_snippet"] = [covered.get(i) for i in range(total)]
    return metrics


# --------------------------------------------------------------------------- providers


class ExperimentProviders:
    """Providers reais para HyDE e embeddings; a geração final vira stub e é contada."""

    def __init__(self, inner: Any):
        self._inner = inner
        self.calls = {"hyde_chat": 0, "generation_stub": 0, "embed_texts": 0}

    @property
    def embedding_key(self) -> str:
        return self._inner.embedding_key

    def chat(self, system: str, user: str) -> str:
        if system.startswith(GENERATION_PREFIX):
            self.calls["generation_stub"] += 1
            return GENERATION_STUB
        self.calls["hyde_chat"] += 1
        return self._inner.chat(system, user)

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls["embed_texts"] += len(texts)
        return self._inner.embed(texts)


# --------------------------------------------------------------------------- execução


def trace_entry(result: dict[str, Any], module: str) -> dict[str, Any]:
    return next((t for t in result["trace"] if t["module"] == module), {})


def compact(ranking: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    return [
        {
            "source": r["source"],
            "position": r["position"],
            "score": round(r["score"], 6),
            "text": r["text"][:160],
        }
        for r in ranking[:limit]
    ]


def run_question(
    variant: str,
    repeat: int,
    question: Question,
    services: Services,
    ks: tuple[int, ...],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Roda a pergunta no orquestrador real e devolve o registro e o ranking completo."""
    start = perf_counter()
    result = Pipeline(services).run(Envelope(question=question.pergunta)).model_dump(mode="json")
    total_ms = (perf_counter() - start) * 1000
    ranking = result["retrieval"].get("embedding", [])
    hyde = trace_entry(result, "hyde")
    record: dict[str, Any] = {
        "variant": variant,
        "repeat": repeat,
        "id": question.id,
        "perfil": question.perfil,
        "responder": question.responder,
        "hyde_status": hyde.get("status"),
        "hyde_ms": hyde.get("duration_ms"),
        "embedding_ms": trace_entry(result, "embedding").get("duration_ms"),
        "pipeline_ms": round(total_ms, 3),
        "hyde_document": result["attributes"].get("hyde"),
        "embedding_telemetry": result["attributes"].get("embedding"),
        "top1_score": ranking[0]["score"] if ranking else None,
        "ranking": compact(ranking, max(ks)),
    }
    if question.responder:
        record.update(ranking_metrics(ranking, question.trechos, ks))
    return record, ranking


def run_hdoc(
    h1_record: dict[str, Any],
    question: Question,
    store: Any,
    providers: Any,
    settings: Settings,
    ks: tuple[int, ...],
) -> dict[str, Any]:
    """Diagnóstico: busca só com o documento hipotético gerado no H1 (sem a pergunta)."""
    vector = providers.embed([h1_record["hyde_document"]])[0]
    hits = store.search_vector(vector, providers.embedding_key, settings.pipeline.candidate_k)
    ranking = [h.model_dump(mode="json") for h in hits]
    record: dict[str, Any] = {
        "variant": "HDOC",
        "repeat": h1_record["repeat"],
        "id": question.id,
        "perfil": question.perfil,
        "responder": question.responder,
        "top1_score": ranking[0]["score"] if ranking else None,
        "ranking": compact(ranking, max(ks)),
    }
    if question.responder:
        record.update(ranking_metrics(ranking, question.trechos, ks))
    return record


def hyde_share_in_top(h1_ranking: list[dict], hdoc_ranking: list[dict], k: int) -> float:
    """Fração do top-k do H1 cujo score veio do vetor do documento hipotético.

    `add_ranking` guarda o maior cosseno de cada trecho; se ele coincide com o cosseno
    do mesmo trecho na busca só com o documento (HDOC), foi o documento que o trouxe.
    """
    hdoc_scores = {(r["source"], r["position"]): r["score"] for r in hdoc_ranking}
    top = h1_ranking[:k]
    if not top:
        return 0.0
    from_doc = sum(
        1
        for r in top
        if (r["source"], r["position"]) in hdoc_scores
        and abs(hdoc_scores[(r["source"], r["position"])] - r["score"]) < 5e-4
    )
    return from_doc / len(top)


# --------------------------------------------------------------------------- resumo


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def metric_names(ks: tuple[int, ...]) -> list[str]:
    return [f"recall@{k}" for k in ks] + [f"ndcg@{k}" for k in ks] + ["hit@1", "mrr"]


def summarize(records: list[dict[str, Any]], ks: tuple[int, ...]) -> dict[str, Any]:
    """Média por variante (sobre perguntas e repetições), por perfil e por repetição."""
    names = metric_names(ks)
    summary: dict[str, Any] = {}
    for variant in dict.fromkeys(r["variant"] for r in records):
        rows = [r for r in records if r["variant"] == variant]
        answerable = [r for r in rows if r["responder"]]
        repeats = sorted({r["repeat"] for r in rows})
        summary[variant] = {
            "geral": {m: _mean([r[m] for r in answerable]) for m in names},
            "por_repeticao": {
                str(rep): {
                    m: _mean([r[m] for r in answerable if r["repeat"] == rep])
                    for m in (f"recall@{MAIN_K}", f"ndcg@{MAIN_K}", "mrr")
                }
                for rep in repeats
            },
            "por_perfil": {
                perfil: {
                    m: _mean([r[m] for r in answerable if r["perfil"] == perfil]) for m in names
                }
                for perfil in ANSWERABLE_PROFILES
                if any(r["perfil"] == perfil for r in answerable)
            },
            "top1_com_resposta": _mean([r["top1_score"] for r in answerable]),
            "top1_sem_resposta": _mean([r["top1_score"] for r in rows if not r["responder"]]),
            "hyde_ms_mediana": statistics.median([r["hyde_ms"] for r in rows if r.get("hyde_ms")])
            if any(r.get("hyde_ms") for r in rows)
            else None,
            "embedding_ms_mediana": statistics.median(
                [r["embedding_ms"] for r in rows if r.get("embedding_ms")]
            )
            if any(r.get("embedding_ms") for r in rows)
            else None,
            "hyde_share_top5": _mean([r.get("hyde_share_top5") for r in rows]),
        }
    return summary


def per_question_means(records: list[dict], variant: str, metric: str) -> dict[str, float]:
    by_id: dict[str, list[float]] = {}
    for r in records:
        if r["variant"] == variant and r["responder"]:
            by_id.setdefault(r["id"], []).append(r[metric])
    return {qid: statistics.fmean(v) for qid, v in by_id.items()}


def _sign(value: float) -> int:
    return 0 if abs(value) < 1e-9 else (1 if value > 0 else -1)


def reading_changes(records: list[dict], base: str, other: str) -> list[dict[str, Any]]:
    """Perguntas em que a métrica original e a modificada apontam leituras diferentes."""
    rec_b = per_question_means(records, base, f"recall@{MAIN_K}")
    rec_o = per_question_means(records, other, f"recall@{MAIN_K}")
    nd_b = per_question_means(records, base, f"ndcg@{MAIN_K}")
    nd_o = per_question_means(records, other, f"ndcg@{MAIN_K}")
    changes = []
    for qid in rec_b:
        d_rec = rec_o[qid] - rec_b[qid]
        d_nd = nd_o[qid] - nd_b[qid]
        if _sign(d_rec) != _sign(d_nd):
            changes.append(
                {"id": qid, "delta_recall@5": round(d_rec, 4), "delta_ndcg@5": round(d_nd, 4)}
            )
    return changes


def _fmt(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _delta(value: float | None, base: float | None) -> str:
    return "—" if value is None or base is None else f"{value - base:+.3f}"


def markdown_tables(summary: dict[str, Any], ks: tuple[int, ...], records: list[dict]) -> str:
    variants = list(summary)
    base = variants[0]
    lines = [
        f"## T1 · Tabela principal (k = {MAIN_K})",
        "",
        "| Configuração | recall@5 (original) | nDCG@5 graduado (modificada) | MRR | hit@1 |",
        "|---|---|---|---|---|",
    ]
    for v in variants:
        g = summary[v]["geral"]
        lines.append(
            f"| {v} | {_fmt(g['recall@5'])} | {_fmt(g['ndcg@5'])} | "
            f"{_fmt(g['mrr'])} | {_fmt(g['hit@1'])} |"
        )
    for v in variants[1:]:
        g, b = summary[v]["geral"], summary[base]["geral"]
        lines.append(
            f"| Δ {v}−{base} | {_delta(g['recall@5'], b['recall@5'])} | "
            f"{_delta(g['ndcg@5'], b['ndcg@5'])} | {_delta(g['mrr'], b['mrr'])} | "
            f"{_delta(g['hit@1'], b['hit@1'])} |"
        )

    lines += ["", "## T2 · recall@k e nDCG@k por corte", ""]
    header = ["k"] + [f"{v} recall" for v in variants] + [f"{v} nDCG" for v in variants]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for k in ks:
        cells = [_fmt(summary[v]["geral"][f"recall@{k}"]) for v in variants]
        cells += [_fmt(summary[v]["geral"][f"ndcg@{k}"]) for v in variants]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")

    lines += ["", "## T3 · Por perfil (recall@5 · nDCG@5)", ""]
    header = ["Perfil"] + [f"{v} r@5" for v in variants] + [f"{v} nDCG@5" for v in variants]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for perfil in ANSWERABLE_PROFILES:
        if perfil not in summary[base]["por_perfil"]:
            continue
        cells = [_fmt(summary[v]["por_perfil"][perfil]["recall@5"]) for v in variants]
        cells += [_fmt(summary[v]["por_perfil"][perfil]["ndcg@5"]) for v in variants]
        lines.append(f"| {perfil} | " + " | ".join(cells) + " |")

    lines += ["", "## T4 · Score do 1º resultado (com × sem resposta na base)", ""]
    lines += ["| Configuração | com resposta | sem resposta | diferença |", "|---|---|---|---|"]
    for v in variants:
        w, wo = summary[v]["top1_com_resposta"], summary[v]["top1_sem_resposta"]
        lines.append(f"| {v} | {_fmt(w)} | {_fmt(wo)} | {_delta(w, wo)} |")

    lines += ["", "## T5 · Custo da preparação da consulta (mediana por consulta)", ""]
    lines += [
        "| Configuração | HyDE (ms) | Embedding (ms) | fração do top-5 vinda do doc. hipotético |",
        "|---|---|---|---|",
    ]
    for v in variants:
        s = summary[v]
        lines.append(
            f"| {v} | {_fmt(s['hyde_ms_mediana'], 1)} | {_fmt(s['embedding_ms_mediana'], 1)} | "
            f"{_fmt(s['hyde_share_top5'], 2)} |"
        )

    lines += ["", "## T6 · Variabilidade entre repetições (recall@5 · nDCG@5 · MRR)", ""]
    lines += ["| Configuração | Repetição | recall@5 | nDCG@5 | MRR |", "|---|---|---|---|---|"]
    for v in variants:
        for rep, m in summary[v]["por_repeticao"].items():
            lines.append(
                f"| {v} | {rep} | {_fmt(m['recall@5'])} | {_fmt(m['ndcg@5'])} | {_fmt(m['mrr'])} |"
            )

    lines += ["", "## T7 · Por pergunta (média das repetições)", ""]
    header = ["Pergunta", "Perfil"]
    for v in variants:
        header += [f"{v} r@5", f"{v} nDCG@5", f"{v} 1ª pos."]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    first = {(r["variant"], r["id"], r["repeat"]): r for r in records}
    ids = list(dict.fromkeys(r["id"] for r in records if r["responder"]))
    for qid in ids:
        perfil = next(r["perfil"] for r in records if r["id"] == qid)
        cells = [qid, perfil]
        for v in variants:
            rec = per_question_means(records, v, "recall@5")[qid]
            nd = per_question_means(records, v, "ndcg@5")[qid]
            fr = first.get((v, qid, 1), {}).get("first_rank")
            cells += [_fmt(rec, 2), _fmt(nd, 2), str(fr or "—")]
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## T8 · Perguntas em que a métrica modificada muda a leitura", ""]
    for v in variants[1:]:
        changes = reading_changes(records, base, v)
        lines.append(
            f"**{v} × {base}:** "
            + (
                ", ".join(
                    f"{c['id']} (Δ recall@5 {c['delta_recall@5']:+.3f}, "
                    f"Δ nDCG@5 {c['delta_ndcg@5']:+.3f})"
                    for c in changes
                )
                or "nenhuma pergunta muda de sentido; a diferença está só na magnitude."
            )
        )
        lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- banco


def ensure_database(admin_url: str, name: str) -> str:
    """Prepara o banco dedicado e devolve sua conexão sem alterar a configuração do RAG."""
    with psycopg.connect(admin_url, autocommit=True, connect_timeout=5) as connection:
        if connection.execute("SELECT current_database()").fetchone()[0] == name:
            raise SystemExit("--database-name deve ser diferente do banco em DATABASE_URL.")
        connection.execute(
            "SELECT pg_advisory_lock(hashtext(%s))", (f"rag_lab.g2.database:{name}",)
        )
        exists = connection.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (name,)
        ).fetchone()
        if not exists:
            connection.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    return make_conninfo(admin_url, dbname=name)


@contextmanager
def isolated_schema(database_url: str) -> Iterator[str]:
    """Usa um esquema exclusivo da rodada, removido ao sair."""
    schema_name = f"g2_{uuid4().hex}"
    schema = sql.Identifier(schema_name)
    options = conninfo_to_dict(database_url).get("options", "")
    search_path = f"-csearch_path={schema_name},public"
    run_url = make_conninfo(database_url, options=f"{options} {search_path}".strip())
    with psycopg.connect(database_url, connect_timeout=5) as connection:
        connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("rag_lab.g2.vector",))
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
    try:
        yield run_url
    finally:
        with psycopg.connect(database_url, connect_timeout=5) as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema))


def ollama_digests(settings: Settings) -> dict[str, str | None]:
    """Digests dos modelos no Ollama, para registrar a versão exata usada."""
    wanted = {"llm": settings.llm.model, "embeddings": settings.embeddings.model}
    found: dict[str, str | None] = dict.fromkeys(wanted)
    try:
        import httpx

        response = httpx.get(f"{settings.embeddings.base_url}/api/tags", timeout=5)
        for model in response.json().get("models", []):
            for role, name in wanted.items():
                if model.get("name") in (name, f"{name}:latest"):
                    found[role] = model.get("digest")
    except Exception:  # noqa: BLE001 - manifesto é informativo
        pass
    return found


def repo_path(path: Path) -> str:
    """Caminho relativo à raiz quando possível, para o manifesto não expor pastas locais."""
    resolved = path.resolve()
    return str(resolved.relative_to(REPO_ROOT)) if resolved.is_relative_to(REPO_ROOT) else str(path)


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def check_configs(b0: Settings, h1: Settings) -> None:
    """Uma técnica por vez: os YAMLs só podem diferir em modules.hyde."""
    dump_b0, dump_h1 = b0.model_dump(), h1.model_dump()
    dump_b0["modules"].pop("hyde")
    dump_h1["modules"].pop("hyde")
    if dump_b0 != dump_h1:
        raise SystemExit("B0 e H1 devem ser idênticos, exceto por modules.hyde.")
    if b0.modules["hyde"].enabled or not h1.modules["hyde"].enabled:
        raise SystemExit("B0 deve ter o HyDE desligado e H1, ligado.")


# --------------------------------------------------------------------------- CLI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--b0", type=Path, default=DEFAULT_B0, help="YAML do baseline")
    parser.add_argument("--h1", type=Path, default=DEFAULT_H1, help="YAML com HyDE ativo")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--database-name", default="rag_g2")
    parser.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS))
    parser.add_argument(
        "--repeats", type=int, default=3, help="repetições (variabilidade do LLM e latência)"
    )
    parser.add_argument("--only", nargs="*", help="ids de perguntas (para testes rápidos)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # console do Windows
    ks = tuple(sorted(set(args.ks) | {MAIN_K}))
    b0 = load_settings(args.b0)
    h1 = load_settings(args.h1)
    check_configs(b0, h1)
    if max(ks) > b0.pipeline.candidate_k:
        raise SystemExit("O maior k não pode passar de pipeline.candidate_k.")

    from rag_lab.ingestion import ingest_directory
    from rag_lab.providers import Providers
    from rag_lab.storage import PostgresStore

    questions = load_gold(args.gold)
    if args.only:
        questions = [q for q in questions if q.id in set(args.only)]
    database_url = ensure_database(b0.database_url, args.database_name)
    real = Providers(b0)
    providers = ExperimentProviders(real)

    records: list[dict[str, Any]] = []
    calls_by_variant: dict[str, dict[str, int]] = {}
    with isolated_schema(database_url) as run_url:
        store = PostgresStore(run_url)
        print(f"Ingerindo {args.corpus} em um esquema novo do banco {args.database_name}...")
        start = perf_counter()
        ingested = ingest_directory(args.corpus, b0, store, real, config_path=args.b0)
        ingest_seconds = perf_counter() - start
        real.embed(["aquecimento do modelo"])
        real.chat("Responda apenas: ok.", "aquecimento")

        for variant, settings in (("B0", b0), ("H1", h1)):
            before = dict(providers.calls)
            services = Services(settings, store, providers)
            for repeat in range(1, max(1, args.repeats) + 1):
                print(f"{variant} · repetição {repeat}/{args.repeats}...")
                for question in questions:
                    record, ranking = run_question(variant, repeat, question, services, ks)
                    expected = "executed" if variant == "H1" else "bypass"
                    if record["hyde_status"] != expected:
                        raise SystemExit(
                            f"{variant}/{question.id}: HyDE {record['hyde_status']} no trace, "
                            f"esperado {expected} (ablação inválida)."
                        )
                    records.append(record)
                    if variant == "H1":
                        hdoc = run_hdoc(record, question, store, real, settings, ks)
                        full_hdoc = hdoc["ranking"]
                        record["hyde_share_top5"] = hyde_share_in_top(
                            record["ranking"], full_hdoc, MAIN_K
                        )
                        records.append(hdoc)
            calls_by_variant[variant] = {
                key: providers.calls[key] - before[key] for key in providers.calls
            }

    summary = summarize(records, ks)
    tables = markdown_tables(summary, ks, records)
    hyde_docs: dict[str, set[str]] = {}
    for r in records:
        if r["variant"] == "H1":
            hyde_docs.setdefault(r["id"], set()).add(r["hyde_document"])
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}-{uuid4().hex[:8]}"
    out_dir = args.out / run_id
    out_dir.mkdir(parents=True)
    manifest = {
        "run_id": run_id,
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "configs": {
            "B0": repo_path(args.b0),
            "H1": repo_path(args.h1),
            "B0_sha256_lf": file_sha256_lf(args.b0),
            "H1_sha256_lf": file_sha256_lf(args.h1),
        },
        "llm_model": b0.llm.model,
        "llm_temperature": b0.llm.temperature,
        "embedding_model": b0.embeddings.model,
        "ollama_digests": ollama_digests(b0),
        "candidate_k": b0.pipeline.candidate_k,
        "ks": list(ks),
        "repeats": args.repeats,
        "gold": repo_path(args.gold),
        "gold_sha256_lf": file_sha256_lf(args.gold),
        "questions": len(questions),
        "documents": len(ingested["documents"]),
        "chunks": ingested["total_chunks"],
        "ingest_seconds": round(ingest_seconds, 2),
        "model_calls": calls_by_variant,
        "distinct_hyde_documents_per_question": {k: len(v) for k, v in hyde_docs.items()},
        "metric_original": f"recall@{MAIN_K} por trecho",
        "metric_modified": (
            f"nDCG@{MAIN_K} graduado: ganho {GAIN_ESSENTIAL:g} (essencial) ou "
            f"{GAIN_COMPLEMENTARY:g} (complementar), desconto 1/log2(posição+1)"
        ),
    }
    payload = {
        "manifest": manifest,
        "summary": summary,
        "reading_changes": reading_changes(records, "B0", "H1"),
        "records": records,
    }
    (out_dir / "resultado.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    header = (
        f"# G2 · Resultados ({run_id})\n\n"
        f"Commit `{manifest['git_commit']}` · LLM `{b0.llm.model}` · embeddings "
        f"`{b0.embeddings.model}` · {len(questions)} perguntas · {ingested['total_chunks']} "
        f"trechos · candidate_k={b0.pipeline.candidate_k} · {args.repeats} repetições\n\n"
        "B0 = só a pergunta · H1 = pergunta + documento hipotético (HyDE no pipeline) · "
        "HDOC = diagnóstico, só o documento hipotético\n\n"
    )
    (out_dir / "tabelas.md").write_text(header + tables, encoding="utf-8")
    print(header + tables)
    print(f"Chamadas aos modelos: {calls_by_variant}")
    print(f"Resultados salvos em {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
