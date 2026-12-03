#!/usr/bin/env bash
# Coleta controlada G7 em banco pgvector dedicado, a partir da raiz do repositório.
set -euo pipefail
cd "$(dirname "$0")/../.."

out_dir=${1:-data/results/g7/reproducao}
: "${DATABASE_URL:?Defina DATABASE_URL para um banco pgvector dedicado e vazio.}"
export RAG_TAG_CLASSIFIER=terms
export OLLAMA_BASE_URL=${OLLAMA_BASE_URL:-http://localhost:11434}

uv run --frozen python - <<'PY'
import os

import psycopg

from experiments.g7.rodar import query_ollama_model_info
from rag_lab.config import load_settings

expected_digests = {
    "embeddinggemma:300m": "85462619ee721b466c5927d109d4cb765861907d5417b9109caebc4e614679f1",
    "llama3.2:3b": "a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72",
    "lfm3:1.7b-q4_K_M": "b36a103fe2f8fbe9df2ceec88b9cfdf842dc04aaabe2b4677d1acf8e16570b5d",
}
settings = load_settings("config/lab.yaml")
if settings.embeddings.model != "embeddinggemma:300m" or settings.embeddings.dimensions != 768:
    raise SystemExit("A configuração da ingestão deve usar embeddinggemma:300m com 768 dimensões.")
for model, expected in expected_digests.items():
    found = query_ollama_model_info(os.environ["OLLAMA_BASE_URL"], model)["digest"]
    if found != expected:
        raise SystemExit(f"Digest inesperado para {model}: {found!r}. Esperado: {expected}.")

with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=5) as connection:
    has_table = connection.execute("SELECT to_regclass('rag_chunks') IS NOT NULL").fetchone()[0]
    if has_table and connection.execute("SELECT EXISTS (SELECT 1 FROM rag_chunks)").fetchone()[0]:
        raise SystemExit("O banco já contém chunks. Use um banco dedicado vazio.")
PY

mkdir -p -- "$(dirname "$out_dir")"
mkdir -- "$out_dir"
uv run --frozen python -m rag_lab.cli --config config/lab.yaml ingest experiments/g7/corpus \
    > "$out_dir/ingestao.json"

collect() {
    local battery=$1 run_id=$2 config=$3 llm=$4
    printf '%s/%s\n' "$battery" "$run_id"
    uv run --frozen python experiments/g7/rodar.py \
        --config "experiments/g7/configs/$config.yaml" --run-id "$run_id" \
        --out-dir "$out_dir/$battery" --llm-model "$llm" \
        --embedding-model embeddinggemma:300m --reps 1 >/dev/null
}

collect rr_vs_rrf 01_rr_bm25_emb e1_rr_bm25_emb llama3.2:3b
collect rr_vs_rrf 02_rrf_k1_bm25_emb e2_rrf_k1_bm25_emb llama3.2:3b
collect rr_vs_rrf 03_rrf_k10_bm25_emb e2_rrf_k10_bm25_emb llama3.2:3b
collect rr_vs_rrf 04_rrf_k60_bm25_emb e2_rrf_k60_bm25_emb llama3.2:3b
collect rr_vs_rrf 05_rrf_k120_bm25_emb e2_rrf_k120_bm25_emb llama3.2:3b
collect rr_vs_rrf 06_rr_todos_3ret e1_rr_todos llama3.2:3b
collect llm_ref_gemma 01_rr_bm25_emb_lfm3 e1_rr_bm25_emb lfm3:1.7b-q4_K_M
collect llm_ref_gemma 04_rrf_k60_bm25_emb_lfm3 e2_rrf_k60_bm25_emb lfm3:1.7b-q4_K_M

for battery in rr_vs_rrf llm_ref_gemma; do
    uv run --frozen python experiments/g7/avaliar.py --runs-dir "$out_dir/$battery" \
        --out-dir "$out_dir/avaliacao/$battery"
done

uv run --frozen python - "$out_dir" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
for battery, expected in (("rr_vs_rrf", 144), ("llm_ref_gemma", 48)):
    path = out / "avaliacao" / battery / "replay_verificacao.json"
    replay = json.loads(path.read_text(encoding="utf-8"))
    if not replay["all_matched"] or replay["total_checked"] != expected:
        raise SystemExit(f"Replay incompleto ou divergente em {path}: {replay}")
PY
