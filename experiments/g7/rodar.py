"""G7 (Fase F9): Coletor experimental controlado com instrumentação de chamadas e manifesto."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any
from urllib.parse import urlsplit

import httpx
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rag_lab.config import Settings, configuration_path, load_settings  # noqa: E402
from rag_lab.contracts import Envelope  # noqa: E402
from rag_lab.modules.base import Services  # noqa: E402
from rag_lab.pipeline import Pipeline  # noqa: E402
from rag_lab.providers import Providers  # noqa: E402
from rag_lab.storage import PostgresStore  # noqa: E402


class InstrumentedProviders:
    """Wrapper fino sobre Providers para contabilizar chamadas e textos por consulta."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.chat_calls = 0
        self.embed_calls = 0
        self.embed_texts = 0

    def reset_counts(self) -> None:
        self.chat_calls = 0
        self.embed_calls = 0
        self.embed_texts = 0

    def snapshot_counts(self) -> dict[str, int]:
        return {
            "chat_calls": self.chat_calls,
            "embed_calls": self.embed_calls,
            "embed_texts": self.embed_texts,
        }

    def chat(self, system: str, user: str) -> str:
        self.chat_calls += 1
        return self._inner.chat(system, user)

    def chat_json(self, system: str, user: str) -> str:
        self.chat_calls += 1
        return self._inner.chat_json(system, user)

    def embed(self, texts: list[str]) -> list[list[float]]:
        batch = list(texts)
        self.embed_calls += 1
        self.embed_texts += len(batch)
        return self._inner.embed(batch)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def file_sha256(path: Path, *, normalize_lf: bool = True) -> str:
    """
    Calcula o SHA-256 determinístico do arquivo.
    Normaliza CRLF -> LF (sha256-lf) para produzir o mesmo hash em Windows e Linux/Docker.
    """
    raw = path.read_bytes()
    if normalize_lf:
        raw = raw.replace(b"\r\n", b"\n")
    return sha256(raw).hexdigest()


def corpus_hashes(corpus_dir: Path) -> dict[str, str]:
    if not corpus_dir.exists() or not corpus_dir.is_dir():
        raise ValueError(f"Diretório de corpus inexistente: {corpus_dir}")
    files = sorted(
        p for p in corpus_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    if not files:
        raise ValueError(f"Nenhum arquivo .md ou .txt encontrado em: {corpus_dir}")
    return {p.name: file_sha256(p) for p in files}


def load_gabarito(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ValueError(f"Arquivo de gabarito não encontrado: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("perguntas"), list):
        raise ValueError(f"Estrutura inválida no gabarito: {path}")
    for item in data["perguntas"]:
        if not isinstance(item, dict) or "id" not in item or "pergunta" not in item:
            raise ValueError("Item de pergunta inválido no gabarito.")
    return data


def _redact_url(raw_url: str) -> str:
    try:
        parts = urlsplit(raw_url)
    except Exception:
        return "<redacted>"
    host = parts.hostname or "localhost"
    port = f":{parts.port}" if parts.port else ""
    scheme = parts.scheme or "http"
    return f"{scheme}://{host}{port}{parts.path}"


def sanitize_settings(settings: Settings) -> dict[str, Any]:
    """Serializa Settings removendo database_url e quaisquer credenciais em URLs."""
    dumped = settings.model_dump(mode="json", exclude={"database_url"})
    for section in ("llm", "embeddings"):
        if isinstance(dumped.get(section), dict) and "base_url" in dumped[section]:
            dumped[section]["base_url"] = _redact_url(str(dumped[section]["base_url"]))
    try:
        db_parts = urlsplit(settings.database_url)
        dumped["database_name"] = db_parts.path.lstrip("/") or "rag"
    except Exception:
        dumped["database_name"] = "rag"
    return dumped


def git_metadata(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    def _run_git(*args: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_root), *args],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return proc.stdout.strip() if proc.returncode == 0 else None
        except Exception:
            return None

    commit = _run_git("rev-parse", "HEAD")
    branch = _run_git("rev-parse", "--abbrev-ref", "HEAD")
    status = _run_git("status", "--porcelain")
    return {
        "commit": commit,
        "branch": branch,
        "git_dirty": bool(status),
    }


def query_ollama_model_info(base_url: str, model: str, dry_run: bool = False) -> dict[str, Any]:
    if dry_run:
        return {
            "model": model,
            "digest": None,
            "modified_at": None,
            "details": None,
            "reason": "dry_run",
        }
    clean_base = base_url.rstrip("/")
    tags_url = clean_base + "/api/tags"
    show_url = clean_base + "/api/show"
    digest: str | None = None
    modified_at: Any = None
    details: Any = None
    candidate_names = {model, f"{model}:latest"} if ":" not in model else {model}

    try:
        tags_resp = httpx.get(tags_url, timeout=3.0)
        tags_resp.raise_for_status()
        tags_payload = tags_resp.json()
        models_list = tags_payload.get("models") if isinstance(tags_payload, dict) else None
        if isinstance(models_list, list):
            for entry in models_list:
                if not isinstance(entry, dict):
                    continue
                entry_name = str(entry.get("name") or entry.get("model") or "")
                if entry_name in candidate_names:
                    raw_digest = entry.get("digest")
                    if isinstance(raw_digest, str) and raw_digest:
                        digest = raw_digest
                    modified_at = entry.get("modified_at")
                    details = entry.get("details")
                    break
    except Exception as exc:
        return {
            "model": model,
            "digest": None,
            "modified_at": None,
            "details": None,
            "reason": f"offline_or_unreachable: {type(exc).__name__}",
        }

    try:
        show_resp = httpx.post(show_url, json={"name": model}, timeout=3.0)
        if show_resp.status_code == 200:
            show_payload = show_resp.json()
            if isinstance(show_payload, dict):
                if modified_at is None:
                    modified_at = show_payload.get("modified_at")
                if details is None:
                    details = show_payload.get("details")
                if digest is None and isinstance(show_payload.get("digest"), str):
                    digest = show_payload["digest"]
    except Exception:
        pass

    return {
        "model": model,
        "digest": digest,
        "modified_at": modified_at,
        "details": details,
        "reason": None if digest is not None else "model_not_found_in_api_tags",
    }


def _parse_filter_list(values: list[str] | None) -> list[str]:
    if not values:
        return []
    items: list[str] = []
    for raw in values:
        for part in raw.split(","):
            cleaned = part.strip()
            if cleaned:
                items.append(cleaned)
    return items


def filter_questions(
    perguntas: list[dict[str, Any]],
    profiles: list[str] | None = None,
    ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    profile_set = set(_parse_filter_list(profiles))
    id_set = set(_parse_filter_list(ids))
    selected: list[dict[str, Any]] = []
    for q in perguntas:
        if profile_set and q.get("perfil") not in profile_set:
            continue
        if id_set and q.get("id") not in id_set:
            continue
        selected.append(q)
    if not selected:
        raise ValueError("Nenhuma pergunta selecionada após aplicar os filtros --profiles/--ids.")
    return selected


def build_manifest(
    *,
    run_id: str,
    config_path: Path,
    settings: Settings,
    gabarito_path: Path,
    gabarito_data: dict[str, Any],
    corpus_dir: Path,
    selected_questions: list[dict[str, Any]],
    reps: int,
    llm_override: str | None = None,
    embedding_override: str | None = None,
    rrf_k_override: int | None = None,
    dry_run: bool = False,
    uv_lock_path: Path | None = None,
    ollama_probe: bool = True,
) -> dict[str, Any]:
    all_questions = gabarito_data.get("perguntas") or []
    status_counts: dict[str, int] = {}
    for q in all_questions:
        st = str(q.get("status_revisao") or "indefinido")
        status_counts[st] = status_counts.get(st, 0) + 1
    gabarito_homologado = bool(all_questions) and all(
        str(q.get("status_revisao") or "")
        not in {"", "pendente_validacao_humana", "pendente", "rascunho"}
        for q in all_questions
    )
    lock_file = uv_lock_path or (REPO_ROOT / "uv.lock")
    uv_sha = file_sha256(lock_file) if lock_file.exists() else None

    if ollama_probe:
        llm_info = query_ollama_model_info(settings.llm.base_url, settings.llm.model, dry_run)
        emb_info = query_ollama_model_info(
            settings.embeddings.base_url, settings.embeddings.model, dry_run
        )
    else:
        llm_info = {"model": settings.llm.model, "digest": None, "reason": "probe_disabled"}
        emb_info = {
            "model": settings.embeddings.model,
            "digest": None,
            "reason": "probe_disabled",
        }

    return {
        "schema": "g7-run-manifest/1",
        "hash_mode": "sha256-lf",
        "run_id": run_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "dry_run": dry_run,
        "git": git_metadata(),
        "environment": {
            "python": platform.python_version(),
            "os": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
        },
        "config_path": config_path.as_posix(),
        "config_name": config_path.stem,
        "config_sha256": file_sha256(config_path),
        "config_effective": sanitize_settings(settings),
        "database_target_sha256": sha256(_redact_url(settings.database_url).encode()).hexdigest(),
        "overrides": {
            "llm_model": llm_override,
            "embedding_model": embedding_override,
            "rrf_k": rrf_k_override,
        },
        "uv_lock_sha256": uv_sha,
        "gabarito_path": gabarito_path.as_posix(),
        "gabarito_sha256": file_sha256(gabarito_path),
        "gabarito_homologado": gabarito_homologado,
        "gabarito_status_counts": status_counts,
        "corpus_dir": corpus_dir.as_posix(),
        "corpus_sha256": corpus_hashes(corpus_dir),
        "ollama_models": {
            "llm": llm_info,
            "embeddings": emb_info,
        },
        "execution_plan": {
            "selected_questions": len(selected_questions),
            "reps": reps,
            "total_runs": len(selected_questions) * reps,
            "question_ids": [str(q["id"]) for q in selected_questions],
            "profiles": sorted({str(q.get("perfil", "")) for q in selected_questions}),
        },
    }


@contextmanager
def _lock_run(run_dir: Path) -> Iterator[None]:
    # O sistema operacional libera a trava se o processo for interrompido.
    with (run_dir / ".collection.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"Já existe uma coleta ativa em {run_dir}.") from exc
        yield


def _write_json(path: Path, data: dict[str, Any]) -> None:
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as output:
            temporary_path = Path(output.name)
            json.dump(data, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _check_existing_run(manifest_path: Path, manifest: dict[str, Any], *, resume: bool) -> None:
    saved_envelopes = (manifest_path.parent / "envelopes").glob("*.json")
    if not manifest_path.exists():
        if next(saved_envelopes, None) is not None:
            raise ValueError("Há envelopes sem manifesto. Use outro --run-id.")
        return

    previous = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if (
        not isinstance(previous, dict)
        or previous.get("schema") != manifest["schema"]
        or previous.get("run_id") != manifest["run_id"]
    ):
        raise ValueError("Manifesto incompatível com a coleta. Use outro --run-id.")
    if previous.get("dry_run") and next(saved_envelopes, None) is None:
        return
    if not resume or manifest["dry_run"] or previous.get("dry_run"):
        raise ValueError("O --run-id já contém uma coleta. Use --resume ou outro --run-id.")

    old_k = previous.get("config_effective", {}).get("pipeline", {}).get("rrf_k")
    if old_k != manifest["config_effective"]["pipeline"]["rrf_k"]:
        raise ValueError("rrf_k incompatível com o manifesto da coleta. Use outro --run-id.")

    for field in ("config_name", "config_effective", "corpus_sha256", "gabarito_sha256"):
        if previous.get(field) != manifest[field]:
            raise ValueError(f"{field} incompatível com o manifesto. Use outro --run-id.")
    old_target = previous.get("database_target_sha256")
    if old_target and old_target != manifest["database_target_sha256"]:
        raise ValueError("Banco incompatível com o manifesto. Use outro --run-id.")

    for provider, model in manifest["ollama_models"].items():
        digest = previous.get("ollama_models", {}).get(provider, {}).get("digest")
        if digest and digest != model["digest"]:
            raise ValueError(
                f"Digest de {provider} incompatível ou indisponível. Confira o modelo no Ollama."
            )

    old_plan = previous["execution_plan"]
    new_plan = manifest["execution_plan"]
    if (
        not set(old_plan["question_ids"]).issubset(new_plan["question_ids"])
        or old_plan["reps"] > new_plan["reps"]
    ):
        raise ValueError("O plano de retomada deve incluir as perguntas e repetições originais.")


def _saved_measurements(
    path: Path, identity: dict[str, Any], question: str, settings: Settings
) -> tuple[float, dict[str, int]] | None:
    try:
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(record, dict) or any(
            record.get(key) != value for key, value in identity.items()
        ):
            return None
        if record.get("rrf_k_override") not in (None, settings.pipeline.rrf_k):
            return None
        envelope = Envelope.model_validate(record["envelope"])
        if envelope.question != question:
            return None
        if settings.modules["hybrid"].enabled:
            telemetry = envelope.attributes["hybrid"]
            if telemetry["params"]["rrf_k"] != settings.pipeline.rrf_k:
                return None

        wall_ms = float(record["wall_time_ms"])
        calls = {
            key: int(record["calls"][key]) for key in ("chat_calls", "embed_calls", "embed_texts")
        }
        if math.isfinite(wall_ms) and wall_ms >= 0 and all(count >= 0 for count in calls.values()):
            return wall_ms, calls
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        pass
    return None


def run_collection(
    args: argparse.Namespace,
    *,
    services_override: Services | None = None,
) -> dict[str, Any]:
    if args.reps < 1:
        raise ValueError("--reps deve ser maior ou igual a 1.")
    rrf_k_override = getattr(args, "rrf_k", None)
    if rrf_k_override is not None and rrf_k_override < 1:
        raise ValueError("--rrf-k deve ser maior ou igual a 1.")
    config_path = configuration_path(args.config)
    if not config_path.exists():
        raise ValueError(f"Arquivo de configuração não encontrado: {config_path}")

    settings = load_settings(config_path)
    if args.llm_model:
        settings.llm.model = args.llm_model
    if args.embedding_model:
        settings.embeddings.model = args.embedding_model
    if rrf_k_override is not None:
        settings.pipeline.rrf_k = rrf_k_override

    gabarito_data = load_gabarito(args.gabarito)
    selected_questions = filter_questions(
        gabarito_data["perguntas"],
        profiles=args.profiles,
        ids=args.ids,
    )
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = args.run_id or f"{timestamp}_{config_path.stem}"

    manifest = build_manifest(
        run_id=run_id,
        config_path=config_path,
        settings=settings,
        gabarito_path=args.gabarito,
        gabarito_data=gabarito_data,
        corpus_dir=args.corpus_dir,
        selected_questions=selected_questions,
        reps=args.reps,
        llm_override=args.llm_model,
        embedding_override=args.embedding_model,
        rrf_k_override=rrf_k_override,
        dry_run=bool(args.dry_run),
        ollama_probe=services_override is None,
    )

    run_dir = Path(args.out_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    resume = bool(getattr(args, "resume", False))
    manifest_path = run_dir / "manifest.json"
    with _lock_run(run_dir):
        _check_existing_run(manifest_path, manifest, resume=resume)
        _write_json(manifest_path, manifest)
        if args.dry_run:
            return manifest

        manifest["summary"] = _collect_envelopes(
            run_dir, manifest, settings, selected_questions, resume, services_override
        )
        _write_json(manifest_path, manifest)
    return manifest


def _collect_envelopes(
    run_dir: Path,
    manifest: dict[str, Any],
    settings: Settings,
    selected_questions: list[dict[str, Any]],
    resume: bool,
    services_override: Services | None,
) -> dict[str, Any]:
    if services_override is not None:
        base_services = services_override
        base_services.settings = settings
    else:
        base_services = Services(
            settings,
            PostgresStore(settings.database_url),
            Providers(settings),
        )

    instrumented = InstrumentedProviders(base_services.providers)
    services = Services(settings, base_services.store, instrumented)
    pipeline = Pipeline(services)

    envelopes_dir = run_dir / "envelopes"
    envelopes_dir.mkdir(parents=True, exist_ok=True)

    total_wall_ms = 0.0
    total_calls = {"chat_calls": 0, "embed_calls": 0, "embed_texts": 0}
    resumed = 0
    executed = 0

    for rep in range(1, manifest["execution_plan"]["reps"] + 1):
        for q in selected_questions:
            qid = str(q["id"])
            perfil = str(q.get("perfil", ""))
            question = str(q["pergunta"])
            out_file = envelopes_dir / f"{qid}__rep{rep}.json"
            identity = {
                "run_id": manifest["run_id"],
                "config_name": manifest["config_name"],
                "question_id": qid,
                "perfil": perfil,
                "rep": rep,
            }

            saved = (
                _saved_measurements(out_file, identity, question, settings)
                if resume and out_file.exists()
                else None
            )
            if saved is not None:
                wall_ms, calls = saved
                resumed += 1
            else:
                instrumented.reset_counts()
                start = perf_counter()
                envelope = pipeline.run(
                    Envelope(
                        question=question,
                        attributes={
                            "grupo": "G7",
                            "run_id": identity["run_id"],
                            "config": identity["config_name"],
                            "pergunta_id": qid,
                            "perfil": perfil,
                            "rep": rep,
                        },
                    )
                )
                wall_ms = round((perf_counter() - start) * 1000.0, 3)
                calls = instrumented.snapshot_counts()
                _write_json(
                    out_file,
                    {
                        **identity,
                        "rrf_k_override": manifest["overrides"]["rrf_k"],
                        "wall_time_ms": wall_ms,
                        "calls": calls,
                        "envelope": envelope.model_dump(mode="json"),
                    },
                )
                executed += 1

            total_wall_ms = round(total_wall_ms + wall_ms, 3)
            for key in total_calls:
                total_calls[key] += calls[key]

    return {
        "completed_runs": resumed + executed,
        "executed_runs": executed,
        "resumed_runs": resumed,
        "total_wall_time_ms": total_wall_ms,
        "total_calls": total_calls,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="G7: Coletor experimental controlado com instrumentação e manifesto."
    )
    parser.add_argument("--config", type=Path, required=True, help="Caminho do YAML experimental")
    parser.add_argument(
        "--gabarito",
        type=Path,
        default=Path("experiments/g7/perguntas_gabarito.yaml"),
        help="Caminho do gabarito YAML (padrão: experiments/g7/perguntas_gabarito.yaml)",
    )
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=Path("experiments/g7/corpus"),
        help="Diretório do corpus autoral .md (padrão: experiments/g7/corpus)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/results/g7"),
        help="Diretório raiz de saída (padrão: data/results/g7)",
    )
    parser.add_argument("--run-id", help="Identificador da execução (padrão: <timestamp>_<config>)")
    parser.add_argument("--reps", type=int, default=1, help="Repetições por pergunta (padrão: 1)")
    parser.add_argument(
        "--profiles",
        nargs="*",
        help="Filtro opcional por perfis (ex.: literal semantica)",
    )
    parser.add_argument(
        "--ids",
        nargs="*",
        help="Filtro opcional por IDs de pergunta (ex.: L02 S02)",
    )
    parser.add_argument("--llm-model", help="Override opcional em memória para llm.model")
    parser.add_argument(
        "--embedding-model", help="Override opcional em memória para embeddings.model"
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=None,
        help="Override opcional em memória para pipeline.rrf_k (>= 1)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reaproveita envelopes válidos de um manifesto compatível com a execução",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Valida YAML, gabarito e hashes SHA-256 sem conectar ao banco ou ao Ollama",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        manifest = run_collection(args)
        print(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except Exception as exc:
        print(f"Erro em rodar.py ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
