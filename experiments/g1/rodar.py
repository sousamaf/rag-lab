"""Compara a referência e o Multi-query no mesmo corpus e esquema descartável."""

from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import statistics
import subprocess
import sys
import unicodedata
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.request import urlopen
from uuid import uuid4

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rag_lab.config import load_settings  # noqa: E402
from rag_lab.contracts import Envelope  # noqa: E402
from rag_lab.modules.base import Services  # noqa: E402

G1_DIR = Path(__file__).resolve().parent
DEFAULT_BASELINE = G1_DIR / "configs" / "baseline.yaml"
DEFAULT_MULTI_QUERY = G1_DIR / "configs" / "multi_query.yaml"
DEFAULT_GOLD = G1_DIR / "perguntas_gabarito.yaml"
DEFAULT_CORPUS = REPO_ROOT / "examples" / "documents"
DEFAULT_OUT = REPO_ROOT / "data" / "results" / "g1"
KS = (1, 3, 5, 10)


class InstrumentedProviders:
    def __init__(self, inner: Any):
        self._inner = inner
        self.embedding_key = inner.embedding_key
        self.reset()

    def reset(self) -> None:
        self.chat_calls = 0
        self.embedding_calls = 0
        self.embedding_texts = 0
        self.chat_ms = 0.0
        self.embedding_ms = 0.0

    def snapshot(self) -> dict[str, int | float]:
        return {
            "chat_calls": self.chat_calls,
            "embedding_calls": self.embedding_calls,
            "embedding_texts": self.embedding_texts,
            "chat_ms": round(self.chat_ms, 3),
            "embedding_ms": round(self.embedding_ms, 3),
        }

    def chat(self, system: str, user: str) -> str:
        start = perf_counter()
        try:
            return self._inner.chat(system, user)
        finally:
            self.chat_calls += 1
            self.chat_ms += (perf_counter() - start) * 1000

    def chat_json(self, system: str, user: str) -> str:
        start = perf_counter()
        try:
            return self._inner.chat_json(system, user)
        finally:
            self.chat_calls += 1
            self.chat_ms += (perf_counter() - start) * 1000

    def embed(self, texts: list[str]) -> list[list[float]]:
        start = perf_counter()
        try:
            return self._inner.embed(texts)
        finally:
            self.embedding_calls += 1
            self.embedding_texts += len(texts)
            self.embedding_ms += (perf_counter() - start) * 1000

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def load_questions(path: Path) -> list[dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    questions = data.get("perguntas") if isinstance(data, dict) else None
    if not isinstance(questions, list) or not questions:
        raise ValueError(f"Gabarito sem perguntas válidas: {path}")
    return questions


def file_hash(path: Path) -> str:
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(re.findall(r"\w+", without_accents, flags=re.UNICODE))


def chunk_matches(chunk: dict[str, Any], snippet: str) -> bool:
    target = normalize(snippet)
    return bool(target) and target in normalize(chunk.get("text", ""))


def ranking_metrics(
    ranking: list[dict[str, Any]], snippets: list[str], ks: tuple[int, ...] = KS
) -> dict[str, Any]:
    found: dict[int, int] = {}
    for rank, chunk in enumerate(ranking, start=1):
        for index, snippet in enumerate(snippets):
            if index not in found and chunk_matches(chunk, snippet):
                found[index] = rank
    first_rank = min(found.values(), default=None)
    total = len(snippets)
    return {
        **{
            f"recall@{k}": sum(rank <= k for rank in found.values()) / total if total else 0.0
            for k in ks
        },
        "mrr": 1 / first_rank if first_rank else 0.0,
        "first_rank": first_rank,
    }


def _jaccard(first: str, second: str) -> float:
    a, b = set(normalize(first).split()), set(normalize(second).split())
    return len(a & b) / len(a | b) if a | b else 0.0


def query_stats(queries: list[str]) -> dict[str, Any]:
    alternatives = queries[1:]
    pairwise = [_jaccard(a, b) for a, b in combinations(alternatives, 2)]
    return {
        "reformulations": len(alternatives),
        "unique_reformulations": len({normalize(query) for query in alternatives}),
        "mean_jaccard_with_original": (
            statistics.fmean(_jaccard(queries[0], query) for query in alternatives)
            if alternatives
            else None
        ),
        "mean_pairwise_jaccard": statistics.fmean(pairwise) if pairwise else None,
    }


def _metrics_for_question(
    envelope: dict[str, Any], question: dict[str, Any]
) -> dict[str, Any]:
    ranking = envelope.get("retrieval", {}).get("embedding", [])
    snippets = question.get("trechos_relevantes") or []
    metrics = (
        ranking_metrics(ranking, snippets)
        if question.get("responder") and snippets
        else {}
    )
    return {
        **metrics,
        "top1_score": ranking[0]["score"] if ranking else None,
        "query_stats": query_stats(envelope.get("queries", [])),
    }


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for variant in ("baseline", "multi_query"):
        rows = [record for record in records if record["variant"] == variant]
        answerable = [record for record in rows if record["responder"]]
        metrics = ("recall@1", "recall@3", "recall@5", "recall@10", "mrr")
        result[variant] = {
            "answerable_questions": len(answerable),
            **{
                metric: statistics.fmean(record[metric] for record in answerable)
                if answerable
                else None
                for metric in metrics
            },
            "median_wall_ms": statistics.median(record["wall_ms"] for record in rows)
            if rows
            else None,
            "mean_chat_calls": statistics.fmean(record["calls"]["chat_calls"] for record in rows)
            if rows
            else None,
            "mean_reformulations": statistics.fmean(
                record["query_stats"]["reformulations"] for record in rows
            )
            if rows
            else None,
            "mean_jaccard_with_original": statistics.fmean(
                record["query_stats"]["mean_jaccard_with_original"]
                for record in rows
                if record["query_stats"]["mean_jaccard_with_original"] is not None
            )
            if any(
                record["query_stats"]["mean_jaccard_with_original"] is not None
                for record in rows
            )
            else None,
            "mean_pairwise_jaccard": statistics.fmean(
                record["query_stats"]["mean_pairwise_jaccard"]
                for record in rows
                if record["query_stats"]["mean_pairwise_jaccard"] is not None
            )
            if any(
                record["query_stats"]["mean_pairwise_jaccard"] is not None
                for record in rows
            )
            else None,
        }
    return result


def _git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _ollama_digest(base_url: str, model: str) -> dict[str, str | None]:
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with urlopen(url, timeout=3) as response:
            models = json.load(response).get("models", [])
    except OSError as error:
        return {"digest": None, "unavailable": type(error).__name__}
    for item in models:
        if item.get("name") in {model, f"{model}:latest"}:
            return {"digest": item.get("digest"), "unavailable": None}
    return {"digest": None, "unavailable": "model_not_found"}


@contextmanager
def isolated_schema(database_url: str):
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    schema_name = f"g1_{uuid4().hex}"
    schema = sql.Identifier(schema_name)
    options = conninfo_to_dict(database_url).get("options", "")
    run_url = make_conninfo(
        database_url,
        options=f"{options} -csearch_path={schema_name},public".strip(),
    )
    with psycopg.connect(database_url, connect_timeout=5) as connection:
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
    try:
        yield run_url
    finally:
        with psycopg.connect(database_url, connect_timeout=5) as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--multi-query", type=Path, default=DEFAULT_MULTI_QUERY)
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--repeats", type=int, default=3)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.repeats < 1:
        raise ValueError("--repeats deve ser pelo menos 1.")
    baseline = load_settings(args.baseline)
    multi_query = load_settings(args.multi_query)
    baseline_data = baseline.model_dump()
    multi_query_data = multi_query.model_dump()
    baseline_data["modules"]["multi_query"]["enabled"] = None
    multi_query_data["modules"]["multi_query"]["enabled"] = None
    if baseline_data != multi_query_data:
        raise ValueError("As configurações devem diferir somente no switch Multi-query.")
    if baseline.modules["multi_query"].enabled or not multi_query.modules["multi_query"].enabled:
        raise ValueError("Os switches Multi-query das configurações estão invertidos.")
    if not baseline.modules["embedding"].enabled:
        raise ValueError("O recuperador Embedding deve estar ativo nas duas configurações.")
    questions = load_questions(args.gold)
    if not args.corpus.is_dir():
        raise ValueError(f"Corpus inexistente: {args.corpus}")

    from rag_lab.ingestion import ingest_directory
    from rag_lab.pipeline import Pipeline
    from rag_lab.providers import Providers
    from rag_lab.storage import PostgresStore

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    out_dir = args.out / run_id
    envelope_dir = out_dir / "envelopes"
    envelope_dir.mkdir(parents=True)
    config_dir = out_dir / "configs"
    config_dir.mkdir()
    shutil.copyfile(args.baseline, config_dir / "baseline.yaml")
    shutil.copyfile(args.multi_query, config_dir / "multi_query.yaml")
    shutil.copyfile(args.gold, out_dir / "perguntas_gabarito.yaml")

    providers = InstrumentedProviders(Providers(baseline))
    providers.embed(["Aquecimento do modelo de embeddings."])
    providers.chat("Responda somente OK.", "Aquecimento do modelo de chat.")
    records: list[dict[str, Any]] = []
    with isolated_schema(baseline.database_url) as run_url:
        store = PostgresStore(run_url)
        ingest = ingest_directory(
            args.corpus,
            baseline,
            store,
            providers,
            config_path=args.baseline,
        )
        for question in questions:
            for repeat in range(1, args.repeats + 1):
                for variant, settings in (
                    ("baseline", baseline),
                    ("multi_query", multi_query),
                ):
                    providers.reset()
                    start = perf_counter()
                    result = Pipeline(Services(settings, store, providers)).run(
                        Envelope(question=question["pergunta"])
                    )
                    wall_ms = (perf_counter() - start) * 1000
                    envelope = result.model_dump(mode="json")
                    calls = providers.snapshot()
                    record = {
                        "variant": variant,
                        "id": question["id"],
                        "perfil": question["perfil"],
                        "responder": question["responder"],
                        "repeat": repeat,
                        "wall_ms": round(wall_ms, 3),
                        "calls": calls,
                        **_metrics_for_question(envelope, question),
                    }
                    records.append(record)
                    path = envelope_dir / f"{variant}_{question['id']}_r{repeat}.json"
                    path.write_text(
                        json.dumps(envelope, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )

    manifest = {
        "run_id": run_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "corpus": str(args.corpus.relative_to(REPO_ROOT))
        if args.corpus.is_relative_to(REPO_ROOT)
        else str(args.corpus),
        "corpus_sha256_lf": {
            path.relative_to(args.corpus).as_posix(): file_hash(path)
            for path in sorted(args.corpus.rglob("*"))
            if path.is_file() and path.suffix.lower() in {".txt", ".md"}
        },
        "gold_sha256_lf": file_hash(args.gold),
        "configs_sha256_lf": {
            "baseline": file_hash(args.baseline),
            "multi_query": file_hash(args.multi_query),
        },
        "llm": {
            "provider": baseline.llm.provider,
            "model": baseline.llm.model,
            "temperature": baseline.llm.temperature,
        },
        "llm_digest": _ollama_digest(baseline.llm.base_url, baseline.llm.model)
        if baseline.llm.provider == "ollama"
        else None,
        "embeddings": {
            "provider": baseline.embeddings.provider,
            "model": baseline.embeddings.model,
            "dimensions": baseline.embeddings.dimensions,
        },
        "embedding_digest": _ollama_digest(
            baseline.embeddings.base_url, baseline.embeddings.model
        )
        if baseline.embeddings.provider == "ollama"
        else None,
        "candidate_k": baseline.pipeline.candidate_k,
        "top_k": baseline.pipeline.top_k,
        "expanded_queries": baseline.pipeline.expanded_queries,
        "repeats": args.repeats,
        "warmup": {
            "chat_calls": 1,
            "embedding_calls": 1,
            "excluded_from_per_query_counts": True,
        },
        "documents": ingest["documents"],
        "total_chunks": ingest["total_chunks"],
        "evaluation": {
            "retrieval_metrics": "recall@k and MRR over manually annotated relevant snippets",
            "redundancy_proxy": "token-set Jaccard; not a semantic-equivalence judgment",
            "answer_quality": "manual review of saved answers and citations",
        },
    }
    result_data = {"manifest": manifest, "summary": summarize(records), "records": records}
    (out_dir / "resultado.json").write_text(
        json.dumps(result_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result_data["summary"], ensure_ascii=False, indent=2))
    print(f"Envelopes e manifesto salvos em {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
