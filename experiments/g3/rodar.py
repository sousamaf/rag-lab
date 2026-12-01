"""Executa a bateria G3 e salva um envelope ou uma falha para cada pergunta."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.parse import urlsplit

import httpx
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from rag_lab.config import Settings, load_settings  # noqa: E402
from rag_lab.contracts import Envelope  # noqa: E402
from rag_lab.ingestion import iter_document_chunks  # noqa: E402
from rag_lab.modules.base import Services  # noqa: E402
from rag_lab.modules.decomposicao import DecompositionError  # noqa: E402
from rag_lab.pipeline import Pipeline  # noqa: E402
from rag_lab.providers import Providers  # noqa: E402
from rag_lab.storage import PostgresStore  # noqa: E402

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIGS = [
    ROOT / "configs" / f"{name}.yaml"
    for name in ("baseline", "referencia", "estruturada", "decomposicao")
]


def digest(path: Path) -> str:
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git_info() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        result = subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False
        )
        return result.stdout.strip() if result.returncode == 0 else None

    return {
        "commit": run("rev-parse", "HEAD"),
        "dirty": bool(run("status", "--porcelain")),
    }


def model_digest(base_url: str, model: str) -> str | None:
    """Busca o digest local no Ollama; ausência de metadados não altera a execução."""
    try:
        response = httpx.get(base_url.rstrip("/") + "/api/tags", timeout=3)
        response.raise_for_status()
        for item in response.json().get("models", []):
            if item.get("name") == model:
                return item.get("digest")
    except (httpx.HTTPError, ValueError, TypeError, AttributeError):
        pass
    return None


def public_endpoint(url: str) -> str:
    parts = urlsplit(url)
    port = f":{parts.port}" if parts.port else ""
    return f"{parts.scheme}://{parts.hostname}{port}{parts.path}"


class InstrumentedProviders:
    """Conta chamadas reais e pode omitir só a geração final da resposta."""

    def __init__(self, inner: Providers, *, mode: str) -> None:
        self.inner = inner
        self.mode = mode
        self.reset()

    def reset(self) -> None:
        self.chat_calls = 0
        self.embed_calls = 0
        self.embed_texts = 0
        self.generation_skipped = 0

    def counts(self) -> dict[str, int]:
        return {
            "chat_calls": self.chat_calls,
            "embed_calls": self.embed_calls,
            "embed_texts": self.embed_texts,
            "generation_skipped": self.generation_skipped,
        }

    def chat(self, system: str, user: str) -> str:
        if self.mode == "retrieval" and system.startswith("Você é um assistente didático."):
            self.generation_skipped += 1
            return "[Geração final omitida na avaliação de recuperação]"
        self.chat_calls += 1
        return self.inner.chat(system, user)

    def chat_json(self, system: str, user: str, *, schema: dict) -> str:
        self.chat_calls += 1
        return self.inner.chat_json(system, user, schema=schema)

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.embed_calls += 1
        self.embed_texts += len(texts)
        return self.inner.embed(texts)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def load_plan(args: argparse.Namespace) -> tuple[list[dict], dict[str, Settings]]:
    gold = yaml.safe_load(args.gabarito.read_text(encoding="utf-8"))
    questions = gold["perguntas"]
    if args.ids:
        wanted = set(args.ids)
        questions = [q for q in questions if q["id"] in wanted]
        if len(questions) != len(wanted):
            raise ValueError("--ids contém pergunta inexistente no gabarito")
    if not questions:
        raise ValueError("Nenhuma pergunta selecionada")

    settings = {path.stem: load_settings(path) for path in args.configs}
    if len(settings) != len(args.configs):
        raise ValueError("Cada configuração precisa de um nome de arquivo distinto")
    common: list[dict] = []
    for name, s in settings.items():
        active = [r for r in ("tfidf", "bm25", "embedding") if s.modules[r].enabled]
        if active != ["embedding"] or any(
            s.modules[m].enabled
            for m in ("multi_query", "hyde", "hybrid", "reranking", "sentence", "compressao")
        ):
            raise ValueError(f"{name}: a bateria G3 exige somente Embedding e Decomposição")
        clean = s.model_dump(mode="json")
        clean["modules"]["decomposicao"] = None
        common.append(clean)
    if any(item != common[0] for item in common[1:]):
        raise ValueError("Os YAMLs devem diferir apenas nas opções da Decomposição")
    return questions, settings


def verify_database_corpus(store: PostgresStore, corpus_dir: Path, max_chars: int) -> None:
    expected = {
        (chunk.source, chunk.position): chunk.text
        for document in iter_document_chunks(corpus_dir, max_chars)
        for chunk in document
    }
    actual = {(chunk.source, chunk.position): chunk.text for chunk in store.all_chunks()}
    if actual != expected:
        raise ValueError(
            "O banco não contém exatamente o corpus G3; use um banco dedicado e reingira "
            "experiments/g3/corpus antes de executar a bateria."
        )


def check_trace(envelope: dict, settings: Settings) -> None:
    trace = next(item for item in envelope["trace"] if item["module"] == "decomposicao")
    enabled = settings.modules["decomposicao"].enabled
    if enabled:
        assert trace["status"] == "executed"
        assert "decomposicao" in envelope["attributes"]
    else:
        assert trace["status"] == "bypass"
        assert "decomposicao" not in envelope["attributes"]
        assert envelope["queries"] == [envelope["question"]]


def collect(args: argparse.Namespace) -> dict[str, Any]:
    if args.reps < 1:
        raise ValueError("--reps deve ser maior que zero")
    questions, settings = load_plan(args)
    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + f"_{args.mode}"
    if Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("--run-id deve ser um nome simples, sem diretórios")
    run_dir = args.out_dir / run_id
    config_hashes = {path.stem: digest(path) for path in args.configs}
    signature = {
        "gabarito_sha256": digest(args.gabarito),
        "corpus_sha256": {p.name: digest(p) for p in sorted(args.corpus_dir.glob("*.md"))},
        "config_sha256": config_hashes,
        "mode": args.mode,
        "dry_run": args.dry_run,
        "question_ids": [q["id"] for q in questions],
        "reps": args.reps,
    }
    manifest_path = run_dir / "manifest.json"
    if run_dir.exists():
        if not args.resume or not manifest_path.exists():
            raise ValueError(f"Diretório de execução existente: {run_dir}; use --resume")
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["signature"] != signature:
            raise ValueError("--resume exige os mesmos arquivos, perguntas, modo e repetições")
        manifest = previous
    else:
        run_dir.mkdir(parents=True)
        first = next(iter(settings.values()))
        db = urlsplit(first.database_url)
        manifest = {
            "schema": "g3-manifest/1",
            "run_id": run_id,
            "created_utc": datetime.now(UTC).isoformat(),
            "signature": signature,
            "git": git_info(),
            "environment": {
                "python": platform.python_version(),
                "os": platform.platform(),
                "machine": platform.machine(),
                "cpu_count": os.cpu_count(),
            },
            "database": {"host": db.hostname, "port": db.port, "name": db.path.lstrip("/")},
            "models": {
                "chat": {
                    "name": first.llm.model,
                    "endpoint": public_endpoint(first.llm.base_url),
                    "digest": None
                    if args.dry_run
                    else model_digest(first.llm.base_url, first.llm.model),
                },
                "embedding": {
                    "name": first.embeddings.model,
                    "endpoint": public_endpoint(first.embeddings.base_url),
                    "digest": None
                    if args.dry_run
                    else model_digest(first.embeddings.base_url, first.embeddings.model),
                },
            },
            "configs": {
                name: {
                    "decomposicao": s.modules["decomposicao"].model_dump(),
                    "top_k": s.pipeline.top_k,
                    "candidate_k": s.pipeline.candidate_k,
                    "expanded_queries": s.pipeline.expanded_queries,
                }
                for name, s in settings.items()
            },
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        config_dir = run_dir / "configs"
        config_dir.mkdir()
        for path in args.configs:
            effective = settings[path.stem].model_dump(mode="json")
            effective["database_url"] = "<redacted>"
            for section in ("llm", "embeddings"):
                effective[section]["base_url"] = public_endpoint(effective[section]["base_url"])
            (config_dir / f"{path.stem}.effective.redacted.yaml").write_text(
                yaml.safe_dump(effective, allow_unicode=True, sort_keys=False), encoding="utf-8"
            )
    if args.dry_run:
        return manifest

    store = PostgresStore(next(iter(settings.values())).database_url)
    verify_database_corpus(
        store, args.corpus_dir, next(iter(settings.values())).pipeline.max_sentence_chars
    )
    fatal: Exception | None = None
    for name, s in settings.items():
        providers = InstrumentedProviders(Providers(s), mode=args.mode)
        pipeline = Pipeline(Services(s, store, providers))
        folder = run_dir / name
        folder.mkdir(exist_ok=True)
        for rep in range(1, args.reps + 1):
            for question in questions:
                path = folder / f"{question['id']}__rep{rep}.json"
                if args.resume and path.exists():
                    record = json.loads(path.read_text(encoding="utf-8"))
                    if record.get("question_id") == question["id"] and record.get("status") in {
                        "ok",
                        "decomposition_error",
                    }:
                        continue
                providers.reset()
                start = perf_counter()
                record: dict[str, Any] = {
                    "schema": "g3-record/1",
                    "run_id": run_id,
                    "config": name,
                    "mode": args.mode,
                    "question_id": question["id"],
                    "perfil": question["perfil"],
                    "rep": rep,
                    "question": question["pergunta"],
                }
                try:
                    envelope = pipeline.run(Envelope(question=question["pergunta"])).model_dump(
                        mode="json"
                    )
                    check_trace(envelope, s)
                    record.update(status="ok", envelope=envelope)
                except DecompositionError as exc:
                    record.update(status="decomposition_error", error=str(exc))
                except Exception as exc:
                    record.update(status="error", error=type(exc).__name__)
                    fatal = exc
                record["wall_ms"] = round((perf_counter() - start) * 1000, 3)
                record["calls"] = providers.counts()
                path.write_text(
                    json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                if fatal:
                    break
            if fatal:
                break
        if fatal:
            break

    records = [json.loads(p.read_text(encoding="utf-8")) for p in run_dir.glob("*/*.json")]
    manifest["summary"] = {
        "planned": len(settings) * len(questions) * args.reps,
        "saved": len(records),
        "ok": sum(r["status"] == "ok" for r in records),
        "decomposition_error": sum(r["status"] == "decomposition_error" for r in records),
        "error": sum(r["status"] == "error" for r in records),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if fatal:
        raise RuntimeError(
            f"Falha de infraestrutura ou pipeline: {type(fatal).__name__}"
        ) from fatal
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Coletor da comparação controlada G3")
    parser.add_argument("--configs", type=Path, nargs="+", default=DEFAULT_CONFIGS)
    parser.add_argument("--gabarito", type=Path, default=ROOT / "perguntas_gabarito.yaml")
    parser.add_argument("--corpus-dir", type=Path, default=ROOT / "corpus")
    parser.add_argument("--out-dir", type=Path, default=REPO / "data" / "results" / "g3")
    parser.add_argument("--mode", choices=("retrieval", "full"), default="retrieval")
    parser.add_argument("--ids", nargs="*", help="Piloto com IDs específicos")
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--run-id", help="Identificador fixo para permitir --resume")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Valida o plano sem acessar banco")
    args = parser.parse_args()
    try:
        result = collect(args)
        print(
            json.dumps(
                {"run_id": result["run_id"], "summary": result.get("summary")}, ensure_ascii=False
            )
        )
        return 0
    except Exception as exc:
        print(f"Falha no coletor G3: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
