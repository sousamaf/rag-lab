"""Executa a bateria G3 e salva um envelope ou uma falha para cada pergunta."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.parse import urlsplit

import httpx
import yaml

from rag_lab.config import Settings, load_settings
from rag_lab.contracts import Envelope
from rag_lab.ingestion import iter_document_chunks
from rag_lab.modules.base import Services
from rag_lab.modules.decomposicao import DecompositionError
from rag_lab.pipeline import Pipeline
from rag_lab.providers import Providers
from rag_lab.storage import PostgresStore

REPOSITORY = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parent
ARMS = ("baseline", "referencia", "estruturada", "decomposicao")
RETRIEVERS = ("embedding", "bm25")
# O prompt de geração vem de pipeline.py; o prefixo identifica a chamada que a recuperação omite.
GENERATION_PROMPT = "Você é um assistente didático."
SKIPPED_ANSWER = "[Geração final omitida na avaliação de recuperação]"
OTHER_MODULES = ("multi_query", "hyde", "hybrid", "reranking", "sentence", "compressao")
FINISHED_STATUSES = {"ok", "decomposition_error"}


def calculate_digest(path: Path) -> str:
    # Normaliza CRLF para o hash não mudar entre Windows e Linux.
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def run_git(*arguments: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(REPOSITORY), *arguments], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        return None

    return result.stdout.strip()


def get_git_state() -> dict[str, Any]:
    return {
        "commit": run_git("rev-parse", "HEAD"),
        "dirty": bool(run_git("status", "--porcelain")),
    }


def get_model_digest(base_url: str, model: str) -> str | None:
    """Sem metadados do Ollama o manifesto fica sem digest, mas a execução continua."""
    try:
        response = httpx.get(base_url.rstrip("/") + "/api/tags", timeout=3)
        response.raise_for_status()
        for item in response.json().get("models", []):
            if item.get("name") == model:
                return item.get("digest")
    except (httpx.HTTPError, ValueError, TypeError, AttributeError):
        return None

    return None


def format_public_endpoint(url: str) -> str:
    """Remove usuário e senha da URL antes de gravá-la no manifesto."""
    parts = urlsplit(url)
    port = f":{parts.port}" if parts.port else ""
    return f"{parts.scheme}://{parts.hostname}{port}{parts.path}"


class InstrumentedProviders:
    """Conta chamadas reais e pode omitir só a geração final da resposta."""

    def __init__(self, inner: Providers, *, mode: str) -> None:
        self.inner = inner
        self.should_skip_generation = mode == "retrieval"
        self.reset()

    def reset(self) -> None:
        self.chat_calls = 0
        self.embed_calls = 0
        self.embed_texts = 0
        self.generation_skipped = 0

    def get_counts(self) -> dict[str, int]:
        return {
            "chat_calls": self.chat_calls,
            "embed_calls": self.embed_calls,
            "embed_texts": self.embed_texts,
            "generation_skipped": self.generation_skipped,
        }

    def chat(self, system: str, user: str) -> str:
        if self.should_skip_generation and system.startswith(GENERATION_PROMPT):
            self.generation_skipped += 1
            return SKIPPED_ANSWER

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


def select_questions(gold_path: Path, question_ids: list[str] | None) -> list[dict]:
    gold = yaml.safe_load(gold_path.read_text(encoding="utf-8"))
    questions = gold["perguntas"]
    if question_ids:
        wanted = set(question_ids)
        questions = [question for question in questions if question["id"] in wanted]
        if len(questions) != len(wanted):
            raise ValueError("--ids contém pergunta inexistente no gabarito")
    if not questions:
        raise ValueError("Nenhuma pergunta selecionada")

    return questions


@dataclass
class BatteryPlan:
    questions: list[dict]
    settings_by_arm: dict[str, Settings]
    retriever: str


def build_default_configs(retriever: str) -> list[Path]:
    # Os YAMLs de Embedding ficam na raiz de configs/ para manter os hashes da primeira bateria.
    config_dir = ROOT / "configs" if retriever == "embedding" else ROOT / "configs" / retriever
    return [config_dir / f"{arm}.yaml" for arm in ARMS]


def check_arms(settings_by_arm: dict[str, Settings]) -> str:
    """Os braços só diferem na Decomposição e usam um único recuperador; devolve qual é."""
    common_settings = []
    for arm, settings in settings_by_arm.items():
        enabled_retrievers = [
            name for name in ("tfidf", *RETRIEVERS) if settings.modules[name].enabled
        ]
        has_other_module = any(settings.modules[name].enabled for name in OTHER_MODULES)
        has_single_retriever = len(enabled_retrievers) == 1 and enabled_retrievers[0] in RETRIEVERS
        if not has_single_retriever or has_other_module:
            raise ValueError(
                f"{arm}: a bateria G3 exige Decomposição e um único recuperador (Embedding ou BM25)"
            )

        comparable = settings.model_dump(mode="json")
        comparable["modules"]["decomposicao"] = None
        common_settings.append(comparable)

    for comparable in common_settings[1:]:
        if comparable != common_settings[0]:
            raise ValueError("Os YAMLs devem diferir apenas nas opções da Decomposição")

    first_settings = next(iter(settings_by_arm.values()))
    for retriever in RETRIEVERS:
        if first_settings.modules[retriever].enabled:
            return retriever
    raise ValueError("Nenhum recuperador ativo")


def build_plan(args: argparse.Namespace) -> BatteryPlan:
    questions = select_questions(args.gabarito, args.ids)
    settings_by_arm = {path.stem: load_settings(path) for path in args.configs}
    if len(settings_by_arm) != len(args.configs):
        raise ValueError("Cada configuração precisa de um nome de arquivo distinto")

    retriever = check_arms(settings_by_arm)
    return BatteryPlan(questions, settings_by_arm, retriever)


def verify_database_corpus(store: PostgresStore, corpus_dir: Path, max_chars: int) -> None:
    expected = {}
    for document in iter_document_chunks(corpus_dir, max_chars):
        for chunk in document:
            expected[(chunk.source, chunk.position)] = chunk.text

    stored = {(chunk.source, chunk.position): chunk.text for chunk in store.all_chunks()}
    if stored != expected:
        raise ValueError(
            "O banco não contém exatamente o corpus G3; use um banco dedicado e reingira "
            "experiments/g3/corpus antes de executar a bateria."
        )


def check_trace(envelope: dict, settings: Settings) -> None:
    trace = next(item for item in envelope["trace"] if item["module"] == "decomposicao")
    if settings.modules["decomposicao"].enabled:
        assert trace["status"] == "executed"
        assert "decomposicao" in envelope["attributes"]
        return

    assert trace["status"] == "bypass"
    assert "decomposicao" not in envelope["attributes"]
    assert envelope["queries"] == [envelope["question"]]


def build_signature(args: argparse.Namespace, questions: list[dict]) -> dict[str, Any]:
    """Identifica a bateria; --resume só continua uma execução com a mesma assinatura."""
    corpus_paths = sorted(args.corpus_dir.glob("*.md"))
    return {
        "gabarito_sha256": calculate_digest(args.gabarito),
        "corpus_sha256": {path.name: calculate_digest(path) for path in corpus_paths},
        "config_sha256": {path.stem: calculate_digest(path) for path in args.configs},
        "mode": args.mode,
        "dry_run": args.dry_run,
        "question_ids": [question["id"] for question in questions],
        "reps": args.reps,
    }


def describe_model(base_url: str, model: str, *, is_dry_run: bool) -> dict[str, Any]:
    model_digest = None if is_dry_run else get_model_digest(base_url, model)
    return {
        "name": model,
        "endpoint": format_public_endpoint(base_url),
        "digest": model_digest,
    }


def build_manifest(
    run_id: str, signature: dict, plan: BatteryPlan, *, is_dry_run: bool
) -> dict[str, Any]:
    first_settings = next(iter(plan.settings_by_arm.values()))
    database = urlsplit(first_settings.database_url)
    configs = {}
    for arm, settings in plan.settings_by_arm.items():
        configs[arm] = {
            "decomposicao": settings.modules["decomposicao"].model_dump(),
            "top_k": settings.pipeline.top_k,
            "candidate_k": settings.pipeline.candidate_k,
            "expanded_queries": settings.pipeline.expanded_queries,
        }

    return {
        "schema": "g3-manifest/1",
        "run_id": run_id,
        "created_utc": datetime.now(UTC).isoformat(),
        "signature": signature,
        "retriever": plan.retriever,
        "git": get_git_state(),
        "environment": {
            "python": platform.python_version(),
            "os": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "database": {
            "host": database.hostname,
            "port": database.port,
            "name": database.path.lstrip("/"),
        },
        "models": {
            "chat": describe_model(
                first_settings.llm.base_url, first_settings.llm.model, is_dry_run=is_dry_run
            ),
            "embedding": describe_model(
                first_settings.embeddings.base_url,
                first_settings.embeddings.model,
                is_dry_run=is_dry_run,
            ),
        },
        "configs": configs,
    }


def write_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_redacted_configs(run_dir: Path, settings_by_arm: dict[str, Settings]) -> None:
    config_dir = run_dir / "configs"
    config_dir.mkdir()
    for arm, settings in settings_by_arm.items():
        effective = settings.model_dump(mode="json")
        effective["database_url"] = "<redacted>"
        for section in ("llm", "embeddings"):
            effective[section]["base_url"] = format_public_endpoint(effective[section]["base_url"])

        content = yaml.safe_dump(effective, allow_unicode=True, sort_keys=False)
        (config_dir / f"{arm}.effective.redacted.yaml").write_text(content, encoding="utf-8")


def is_finished(path: Path, question_id: str) -> bool:
    if not path.exists():
        return False

    record = json.loads(path.read_text(encoding="utf-8"))
    return record.get("question_id") == question_id and record.get("status") in FINISHED_STATUSES


def run_question(
    pipeline: Pipeline,
    providers: InstrumentedProviders,
    settings: Settings,
    record: dict[str, Any],
) -> Exception | None:
    """Preenche o registro; devolve o erro de infraestrutura que deve encerrar a bateria."""
    providers.reset()
    infrastructure_error = None
    start = perf_counter()
    try:
        envelope = pipeline.run(Envelope(question=record["question"])).model_dump(mode="json")
        check_trace(envelope, settings)
        record.update(status="ok", envelope=envelope)
    except DecompositionError as error:
        record.update(status="decomposition_error", error=str(error))
    except Exception as error:
        record.update(status="error", error=type(error).__name__)
        infrastructure_error = error

    record["wall_ms"] = round((perf_counter() - start) * 1000, 3)
    record["calls"] = providers.get_counts()
    return infrastructure_error


def run_arms(
    args: argparse.Namespace, run_id: str, run_dir: Path, plan: BatteryPlan
) -> Exception | None:
    first_settings = next(iter(plan.settings_by_arm.values()))
    store = PostgresStore(first_settings.database_url)
    verify_database_corpus(store, args.corpus_dir, first_settings.pipeline.max_sentence_chars)

    for arm, settings in plan.settings_by_arm.items():
        providers = InstrumentedProviders(Providers(settings), mode=args.mode)
        pipeline = Pipeline(Services(settings, store, providers))
        arm_dir = run_dir / arm
        arm_dir.mkdir(exist_ok=True)
        for rep in range(1, args.reps + 1):
            for question in plan.questions:
                path = arm_dir / f"{question['id']}__rep{rep}.json"
                if args.resume and is_finished(path, question["id"]):
                    continue

                record: dict[str, Any] = {
                    "schema": "g3-record/1",
                    "run_id": run_id,
                    "config": arm,
                    "mode": args.mode,
                    "question_id": question["id"],
                    "perfil": question["perfil"],
                    "rep": rep,
                    "question": question["pergunta"],
                }
                infrastructure_error = run_question(pipeline, providers, settings, record)
                write_json(path, record)
                if infrastructure_error:
                    return infrastructure_error
    return None


def summarize_records(run_dir: Path, planned: int) -> dict[str, int]:
    records = [json.loads(path.read_text(encoding="utf-8")) for path in run_dir.glob("*/*.json")]
    statuses = [record["status"] for record in records]
    return {
        "planned": planned,
        "saved": len(records),
        "ok": statuses.count("ok"),
        "decomposition_error": statuses.count("decomposition_error"),
        "error": statuses.count("error"),
    }


def collect(args: argparse.Namespace) -> dict[str, Any]:
    if args.reps < 1:
        raise ValueError("--reps deve ser maior que zero")

    plan = build_plan(args)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = args.run_id or f"{timestamp}_{plan.retriever}_{args.mode}"
    if Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("--run-id deve ser um nome simples, sem diretórios")

    run_dir = args.out_dir / run_id
    manifest_path = run_dir / "manifest.json"
    signature = build_signature(args, plan.questions)
    if run_dir.exists():
        if not args.resume or not manifest_path.exists():
            raise ValueError(f"Diretório de execução existente: {run_dir}; use --resume")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["signature"] != signature:
            raise ValueError("--resume exige os mesmos arquivos, perguntas, modo e repetições")
    else:
        run_dir.mkdir(parents=True)
        manifest = build_manifest(run_id, signature, plan, is_dry_run=args.dry_run)
        write_json(manifest_path, manifest)
        write_redacted_configs(run_dir, plan.settings_by_arm)
    if args.dry_run:
        return manifest

    infrastructure_error = run_arms(args, run_id, run_dir, plan)
    planned = len(plan.settings_by_arm) * len(plan.questions) * args.reps
    manifest["summary"] = summarize_records(run_dir, planned)
    write_json(manifest_path, manifest)
    if infrastructure_error:
        error_name = type(infrastructure_error).__name__
        raise RuntimeError(
            f"Falha de infraestrutura ou pipeline: {error_name}"
        ) from infrastructure_error

    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Coletor da comparação controlada G3")
    parser.add_argument(
        "--retriever",
        choices=RETRIEVERS,
        default="embedding",
        help="Escolhe os YAMLs padrão da bateria; ignorado quando --configs é informado",
    )
    parser.add_argument("--configs", type=Path, nargs="+")
    parser.add_argument("--gabarito", type=Path, default=ROOT / "perguntas_gabarito.yaml")
    parser.add_argument("--corpus-dir", type=Path, default=ROOT / "corpus")
    parser.add_argument("--out-dir", type=Path, default=REPOSITORY / "data" / "results" / "g3")
    parser.add_argument("--mode", choices=("retrieval", "full"), default="retrieval")
    parser.add_argument("--ids", nargs="*", help="Piloto com IDs específicos")
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--run-id", help="Identificador fixo para permitir --resume")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Valida o plano sem acessar banco")
    args = parser.parse_args()
    if not args.configs:
        args.configs = build_default_configs(args.retriever)
    try:
        manifest = collect(args)
    except Exception as error:
        print(f"Falha no coletor G3: {error}", file=sys.stderr)
        return 1

    output = {"run_id": manifest["run_id"], "summary": manifest.get("summary")}
    print(json.dumps(output, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
