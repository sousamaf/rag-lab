"""G6 · Experimento baseline × prefixo de consulta no módulo Embedding.

Compara, com os mesmos valores de top_k, a recuperação semântica:

- B0: Embedding original, sem prefixo (baseline);
- M1: técnica do G6, prefixo de consulta configurado no YAML (`embedding.query_prefix`);
- M1qa: M1 com o prompt de pergunta-resposta do EmbeddingGemma (só muda o YAML);
- M3: consulta dupla (`embedding.dual_query`): média dos vetores com e sem prefixo;
- M2 (extra): M1 + trechos vetorizados com o prefixo de documento do EmbeddingGemma.
  O M2 roda só aqui: exigiria mudar a ingestão compartilhada para entrar no RAG.

Só o recuperador é avaliado (sem chamar o LLM de geração). Usa o corpus e o gabarito do
G7 (experiments/g7, CC-BY-4.0) e um esquema descartável por rodada no banco `rag_g6`.

Uso (na raiz do repositório; ver experiments/g6/README.md):
    uv run python experiments/g6/rodar.py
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
from rag_lab.modules.embedding import Embedding  # noqa: E402

G6_DIR = Path(__file__).resolve().parent
DEFAULT_B0 = G6_DIR / "configs" / "b0_baseline.yaml"
DEFAULT_M1 = G6_DIR / "configs" / "m1_query_prefix.yaml"
# Variantes extras do próprio módulo (só mudam a seção `embedding:` do YAML).
DEFAULT_EXTRAS = (
    ("M1qa", G6_DIR / "configs" / "m1qa_qa_prefix.yaml"),
    ("M3", G6_DIR / "configs" / "m3_dual_query.yaml"),
)
DEFAULT_GOLD = REPO_ROOT / "experiments" / "g7" / "perguntas_gabarito.yaml"
DEFAULT_CORPUS = REPO_ROOT / "experiments" / "g7" / "corpus"
DEFAULT_OUT = G6_DIR / "results"
DEFAULT_KS = (1, 3, 5, 10)
# Prefixo de documento recomendado no model card do EmbeddingGemma (usado só no M2).
DOCUMENT_PREFIX = "title: none | text: "
ANSWERABLE_PROFILES = ("literal", "semantica", "composta")


# --------------------------------------------------------------------------- gabarito


@dataclass
class Question:
    id: str
    perfil: str
    pergunta: str
    responder: bool
    trechos: list[dict[str, str]] = field(default_factory=list)


def load_gold(path: Path) -> list[Question]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    questions = []
    for item in data["perguntas"]:
        questions.append(
            Question(
                id=item["id"],
                perfil=item["perfil"],
                pergunta=item["pergunta"],
                responder=bool(item["responder"]),
                trechos=[
                    {"fonte": t["fonte"], "trecho": t["trecho"]}
                    for t in item.get("trechos_relevantes") or []
                ],
            )
        )
    return questions


def file_sha256_lf(path: Path) -> str:
    """Hash independente de CRLF/LF, para o mesmo arquivo dar o mesmo hash no Windows e no Linux."""
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# --------------------------------------------------------------------------- métricas


def normalize_text(text: str) -> str:
    """Minúsculas, sem acentos e com espaços colapsados (mesmo critério do G7)."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(without_accents.split())


def chunk_matches(chunk: dict[str, Any], snippet: dict[str, str]) -> bool:
    """Um chunk corresponde ao trecho do gabarito se for da mesma fonte e contiver o texto."""
    if snippet.get("fonte") and chunk.get("source") != snippet["fonte"]:
        return False
    target = normalize_text(snippet.get("trecho", ""))
    return bool(target) and target in normalize_text(chunk.get("text", ""))


def position_weighted_recall(ranks, total: int, k: int) -> float:
    """R_pos@k: recall ponderado pela posição (nDCG@k com relevância binária).

    Cada trecho relevante encontrado na posição r <= k vale 1/log2(r + 1); a soma é dividida
    pelo melhor valor possível para a pergunta (os min(total, k) primeiros lugares ocupados por
    trechos relevantes). Vai de 0 a 1 e, ao contrário do recall@k, distingue um trecho na 1ª
    posição de um na k-ésima: a ordem importa porque o pipeline corta o contexto pelo fim.
    """
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(total, k) + 1))
    if not ideal:
        return 0.0
    return sum(1 / math.log2(r + 1) for r in ranks if r <= k) / ideal


def ranking_metrics(
    ranking: list[dict[str, Any]], snippets: list[dict[str, str]], ks: tuple[int, ...]
) -> dict[str, Any]:
    """recall@k e R_pos@k por trecho, hit@1, MRR e posição do primeiro trecho relevante."""
    covered_at: dict[int, int] = {}
    for rank, chunk in enumerate(ranking, start=1):
        for index, snippet in enumerate(snippets):
            if index not in covered_at and chunk_matches(chunk, snippet):
                covered_at[index] = rank
    first_rank = min(covered_at.values(), default=None)
    total = len(snippets)
    metrics: dict[str, Any] = {
        f"recall@{k}": (sum(1 for r in covered_at.values() if r <= k) / total) if total else 0.0
        for k in ks
    }
    for k in ks:
        metrics[f"rpos@{k}"] = position_weighted_recall(covered_at.values(), total, k)
    metrics["hit@1"] = 1.0 if first_rank == 1 else 0.0
    metrics["mrr"] = 1.0 / first_rank if first_rank else 0.0
    metrics["first_rank"] = first_rank
    return metrics


# --------------------------------------------------------------------------- execução


class KeyedProviders:
    """Mantém os providers reais, mas busca com a chave da base indexada com prefixo (M2)."""

    def __init__(self, inner: Any, embedding_key: str):
        self._inner = inner
        self.embedding_key = embedding_key

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._inner.embed(texts)


def evaluate_variant(
    name: str,
    services: Services,
    questions: list[Question],
    ks: tuple[int, ...],
    repeats: int = 1,
) -> list[dict[str, Any]]:
    """Roda só o módulo Embedding para cada pergunta e devolve um registro por pergunta."""
    records = []
    for question in questions:
        timings, result = [], None
        for _ in range(max(1, repeats)):
            payload = Envelope(question=question.pergunta, queries=[question.pergunta])
            start = perf_counter()
            result = Embedding().run(payload.model_dump(mode="json"), services)
            timings.append((perf_counter() - start) * 1000)
        ranking = result["retrieval"].get("embedding", [])
        record: dict[str, Any] = {
            "variant": name,
            "id": question.id,
            "perfil": question.perfil,
            "responder": question.responder,
            "top1_score": ranking[0]["score"] if ranking else None,
            "latency_ms": statistics.median(timings),
            "ranking": [
                {"source": r["source"], "position": r["position"], "score": r["score"]}
                for r in ranking
            ],
        }
        if question.responder:
            record.update(ranking_metrics(ranking, question.trechos, ks))
        records.append(record)
    return records


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def summarize(records: list[dict[str, Any]], ks: tuple[int, ...]) -> dict[str, Any]:
    """Médias por variante: geral, por perfil, score do 1º resultado e latência."""
    summary: dict[str, Any] = {}
    for variant in dict.fromkeys(r["variant"] for r in records):
        rows = [r for r in records if r["variant"] == variant]
        answerable = [r for r in rows if r["responder"]]
        metric_names = [f"recall@{k}" for k in ks] + [f"rpos@{k}" for k in ks] + ["hit@1", "mrr"]
        summary[variant] = {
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
                [
                    r["top1_score"]
                    for r in rows
                    if not r["responder"] and r["top1_score"] is not None
                ]
            ),
            "latencia_mediana_ms": statistics.median([r["latency_ms"] for r in rows])
            if rows
            else None,
        }
    return summary


def _fmt(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _delta(value: float | None, base: float | None) -> str:
    return "—" if value is None or base is None else f"{value - base:+.3f}"


def markdown_tables(summary: dict[str, Any], ks: tuple[int, ...], records: list[dict]) -> str:
    variants = list(summary)
    base = variants[0]
    others = variants[1:]
    lines = ["## T1 · recall@k (trechos) por top_k", ""]
    header = ["top_k", base] + [h for v in others for h in (v, f"Δ {v}−{base}")]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for k in ks:
        metric = f"recall@{k}"
        b = summary[base]["geral"][metric]
        row = [str(k), _fmt(b)]
        for v in others:
            value = summary[v]["geral"][metric]
            row += [_fmt(value), _delta(value, b)]
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## T1b · R_pos@k (métrica modificada: recall ponderado pela posição)", ""]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for k in ks:
        metric = f"rpos@{k}"
        b = summary[base]["geral"][metric]
        row = [str(k), _fmt(b)]
        for v in others:
            value = summary[v]["geral"][metric]
            row += [_fmt(value), _delta(value, b)]
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## T2 · MRR e hit@1", ""]
    lines += ["| Métrica | " + " | ".join(variants) + " |", "|" + "---|" * (len(variants) + 1)]
    for metric in ("mrr", "hit@1"):
        cells = [_fmt(summary[v]["geral"][metric]) for v in variants]
        lines.append(f"| {metric} | " + " | ".join(cells) + " |")

    lines += ["", "## T3 · Por perfil de pergunta (recall@5 e MRR)", ""]
    header = ["Perfil"] + [f"{v} r@5" for v in variants] + [f"{v} MRR" for v in variants]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for perfil in ANSWERABLE_PROFILES:
        if perfil not in summary[base]["por_perfil"]:
            continue
        r5 = [_fmt(summary[v]["por_perfil"][perfil].get("recall@5")) for v in variants]
        mrr = [_fmt(summary[v]["por_perfil"][perfil]["mrr"]) for v in variants]
        lines.append(f"| {perfil} | " + " | ".join(r5 + mrr) + " |")

    lines += ["", "## T4 · Score do 1º resultado (separação com × sem resposta)", ""]
    lines += ["| Variante | com resposta | sem resposta | diferença |", "|---|---|---|---|"]
    for v in variants:
        with_answer, without = summary[v]["top1_com_resposta"], summary[v]["top1_sem_resposta"]
        lines.append(
            f"| {v} | {_fmt(with_answer)} | {_fmt(without)} | {_delta(with_answer, without)} |"
        )

    lines += ["", "## T5 · Latência do módulo (mediana por consulta)", ""]
    lines += ["| Variante | ms |", "|---|---|"]
    for v in variants:
        lines.append(f"| {v} | {_fmt(summary[v]['latencia_mediana_ms'], 1)} |")

    lines += ["", "## T6 · Posição do 1º trecho relevante por pergunta", ""]
    lines += [
        "| Pergunta | Perfil | " + " | ".join(variants) + " |",
        "|" + "---|" * (len(variants) + 2),
    ]
    by_key = {(r["variant"], r["id"]): r for r in records}
    for question_id in dict.fromkeys(r["id"] for r in records if r["responder"]):
        perfil = by_key[(base, question_id)]["perfil"]
        ranks = [str(by_key[(v, question_id)].get("first_rank") or "—") for v in variants]
        lines.append(f"| {question_id} | {perfil} | " + " | ".join(ranks) + " |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- banco e ingestão


def ensure_database(admin_url: str, name: str) -> str:
    """Prepara o banco dedicado e devolve sua conexão sem alterar a configuração do RAG."""
    with psycopg.connect(admin_url, autocommit=True, connect_timeout=5) as connection:
        if connection.execute("SELECT current_database()").fetchone()[0] == name:
            raise SystemExit("--database-name deve ser diferente do banco em DATABASE_URL.")
        # Serializa a criação do banco para rodadas iniciadas juntas.
        connection.execute(
            "SELECT pg_advisory_lock(hashtext(%s))", (f"rag_lab.g6.database:{name}",)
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
    schema_name = f"g6_{uuid4().hex}"
    schema = sql.Identifier(schema_name)
    options = conninfo_to_dict(database_url).get("options", "")
    search_path = f"-csearch_path={schema_name},public"
    run_url = make_conninfo(database_url, options=f"{options} {search_path}".strip())
    with psycopg.connect(database_url, connect_timeout=5) as connection:
        connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("rag_lab.g6.vector",))
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
    try:
        yield run_url
    finally:
        with psycopg.connect(database_url, connect_timeout=5) as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema))


def ingest_with_document_prefix(
    corpus: Path, settings: Settings, store, providers, key: str
) -> int:
    """Reindexa o corpus com o prefixo de documento (M2), sem alterar a ingestão compartilhada."""
    from rag_lab.ingestion import iter_document_chunks

    total = 0
    for chunks in iter_document_chunks(corpus, settings.pipeline.max_sentence_chars):
        vectors = []
        for start in range(0, len(chunks), 32):
            batch = chunks[start : start + 32]
            vectors.extend(providers.embed([DOCUMENT_PREFIX + c.text for c in batch]))
        store.replace_document(chunks, vectors, key)
        total += len(chunks)
    return total


def model_digest(settings: Settings) -> str | None:
    """Digest do modelo no Ollama, para registrar exatamente qual versão foi usada."""
    if settings.embeddings.provider != "ollama":
        return None
    try:
        import httpx

        response = httpx.get(f"{settings.embeddings.base_url}/api/tags", timeout=5)
        for model in response.json().get("models", []):
            if model.get("name") in (
                settings.embeddings.model,
                f"{settings.embeddings.model}:latest",
            ):
                return model.get("digest")
    except Exception:  # noqa: BLE001 - manifesto é informativo; não interrompe o experimento
        return None
    return None


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------- CLI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--b0", type=Path, default=DEFAULT_B0, help="YAML do baseline")
    parser.add_argument("--m1", type=Path, default=DEFAULT_M1, help="YAML com query_prefix")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--database-name", default="rag_g6", help="banco dedicado do experimento")
    parser.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS))
    parser.add_argument("--repeats", type=int, default=3, help="repetições para medir latência")
    parser.add_argument("--skip-m2", action="store_true", help="não roda a variante extra M2")
    parser.add_argument(
        "--skip-extras", action="store_true", help="não roda as variantes M1qa e M3"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ks = tuple(sorted(set(args.ks)))
    b0 = load_settings(args.b0)
    m1 = load_settings(args.m1)
    if b0.model_dump(exclude={"embedding"}) != m1.model_dump(exclude={"embedding"}):
        raise SystemExit("B0 e M1 devem ser idênticos, exceto pela seção `embedding:`.")
    if b0.embedding.query_prefix or not m1.embedding.query_prefix:
        raise SystemExit("B0 deve ter prefixo vazio e M1 deve definir embedding.query_prefix.")
    if max(ks) > b0.pipeline.candidate_k:
        raise SystemExit("O maior top_k não pode passar de pipeline.candidate_k.")
    variants = [("B0", b0), ("M1", m1)]
    if not args.skip_extras:
        for name, path in DEFAULT_EXTRAS:
            extra = load_settings(path)
            if b0.model_dump(exclude={"embedding"}) != extra.model_dump(exclude={"embedding"}):
                raise SystemExit(f"{name} deve ser idêntico ao B0, exceto pela seção `embedding:`.")
            if not extra.embedding.query_prefix:
                raise SystemExit(f"{name} deve definir embedding.query_prefix.")
            variants.append((name, extra))

    from rag_lab.ingestion import ingest_directory
    from rag_lab.providers import Providers
    from rag_lab.storage import PostgresStore

    questions = load_gold(args.gold)
    database_url = ensure_database(b0.database_url, args.database_name)
    providers = Providers(b0)

    records = []
    m2_seconds = None
    with isolated_schema(database_url) as run_url:
        store = PostgresStore(run_url)
        print(f"Ingerindo {args.corpus} em um esquema novo no banco {args.database_name}...")
        start = perf_counter()
        ingested = ingest_directory(args.corpus, b0, store, providers, config_path=args.b0)
        ingest_seconds = perf_counter() - start
        providers.embed(["aquecimento do modelo"])

        for name, settings in variants:
            print(f"Avaliando {name} com a ingestão da rodada...")
            services = Services(settings, store, providers)
            records += evaluate_variant(name, services, questions, ks, args.repeats)

        if not args.skip_m2:
            print("Vetorizando novamente os trechos com prefixo de documento para avaliar M2...")
            key = f"{providers.embedding_key}|g6-document-prefix"
            start = perf_counter()
            ingest_with_document_prefix(args.corpus, b0, store, providers, key)
            m2_seconds = perf_counter() - start
            services = Services(m1, store, KeyedProviders(providers, key))
            records += evaluate_variant("M2", services, questions, ks, args.repeats)

    summary = summarize(records, ks)
    tables = markdown_tables(summary, ks, records)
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
        "database_name": args.database_name,
        "embedding_model": b0.embeddings.model,
        "embedding_model_digest": model_digest(b0),
        "dimensions": b0.embeddings.dimensions,
        "candidate_k": b0.pipeline.candidate_k,
        "ks": list(ks),
        "repeats": args.repeats,
        "query_prefix_m1": m1.embedding.query_prefix,
        "variants": {name: settings.embedding.model_dump() for name, settings in variants},
        "document_prefix_m2": None if args.skip_m2 else DOCUMENT_PREFIX,
        "gold": str(args.gold.relative_to(REPO_ROOT))
        if args.gold.is_relative_to(REPO_ROOT)
        else str(args.gold),
        "gold_sha256_lf": file_sha256_lf(args.gold),
        "questions": len(questions),
        "documents": len(ingested["documents"]),
        "chunks": ingested["total_chunks"],
        "ingest_seconds": round(ingest_seconds, 2),
        "m2_reindex_seconds": None if m2_seconds is None else round(m2_seconds, 2),
    }
    (out_dir / "resultado.json").write_text(
        json.dumps(
            {"manifest": manifest, "summary": summary, "records": records},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    header = (
        f"# G6 · Resultados ({run_id})\n\n"
        f"Modelo `{b0.embeddings.model}` · {len(questions)} perguntas · "
        f"{ingested['total_chunks']} trechos · candidate_k={b0.pipeline.candidate_k}\n\n"
    )
    (out_dir / "tabelas.md").write_text(header + tables, encoding="utf-8")
    print(header + tables)
    print(f"Resultados salvos em {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
